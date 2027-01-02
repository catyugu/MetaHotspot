#include "multigrid.hpp"
#include "../../../apps/thermoelasticity/block_jacobi.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace thermo::detail {
    using Field = std::vector<Vec>;
    struct Preconditioner::Data {
        using V = Eigen::Vector3d;
        using Mul = std::function<void(const Field&, Field&)>;
        struct Vertex {
            int begin = 0, end = 0;
            int fine;
            std::array<bool, 3> fixed;
        };
        struct Stencil {
            std::array<int, 8> vertices;
            int count = 0;
        };
        std::vector<Vertex> vertices;
        std::vector<Stencil> stencils;
        std::vector<int> incident;
        std::unique_ptr<Aggregation> coarse;
        std::vector<LevelStats> stats;
        Field restrict(const Field& r) const
        {
            Field q(vertices.size());
#pragma omp parallel for schedule(static)
            for (int v = 0; v < int(vertices.size()); ++v) {
                const auto& p = vertices[v];
                V b = V::Zero();
                for (int j = p.begin; j < p.end; ++j) {
                    int i = incident[j];
                    b.noalias() += Eigen::Map<const V>(r[i].data()) / stencils[i].count;
                }
                for (int c = 0; c < 3; ++c)
                    if (!p.fixed[c])
                        q[v][c] = b[c];
            }
            return q;
        }
        V prolong_node(int i, const Field& x) const
        {
            V y = V::Zero();
            const auto& s = stencils[i];
            for (int k = 0; k < s.count; ++k) {
                const auto& p = vertices[s.vertices[k]];
                for (int j = 0; j < 3; ++j)
                    if (!p.fixed[j])
                        y[j] += x[s.vertices[k]][j];
            }
            return y / s.count;
        }
        Mul stiffness;
        FreeMask active;
        mutable Field residual;
        BlockJacobi smoother;
        Data(const std::vector<Vec>& p, const std::vector<int>& order, const std::vector<Element<2>>& elements,
            const FreeMask& free, const Mul& A, const Blocks& blocks, const Q1Blocks& quadrature, int coarsest_dofs)
            : stiffness(A)
            , active(free)
            , residual(p.size())
            , smoother([&] {
                Field work(p.size());
                return BlockJacobi(free, blocks, stiffness, residual, work);
            }())
        {
            using namespace std;
            const int n = p.size();
            if (coarsest_dofs < 1)
                throw invalid_argument("coarsest_dofs must be positive");
            // Q1 shape functions at the 27 reference nodes have equal nonzero weights.
            vector<int> vertex_at_fine(n, -1);
            for (const auto& e : elements)
                for (int a : corners)
                    vertex_at_fine[e.nodes[a]] = 0;
            for (int i : order)
                if (vertex_at_fine[i] == 0) {
                    vertex_at_fine[i] = int(vertices.size());
                    vertices.push_back({0, 0, i, {}});
                }
            stencils.resize(n);
            for (const auto& e : elements)
                for (int a = 0; a < 27; ++a) {
                    int i = e.nodes[a];
                    auto& s = stencils[i];
                    if (s.count)
                        continue;
                    for (int b : corners) {
                        if (abs(a % 3 - b % 3) > 1 || abs(a / 3 % 3 - b / 3 % 3) > 1 || abs(a / 9 - b / 9) > 1)
                            continue;
                        int v = vertex_at_fine[e.nodes[b]];
                        s.vertices[s.count++] = v;
                        ++vertices[v].end;
                        for (int c = 0; c < 3; ++c)
                            if (!free[i][c])
                                vertices[v].fixed[c] = true;
                    }
                }
            int total = 0;
            for (auto& v : vertices) {
                total += v.end;
                v.begin = v.end = total;
            }
            incident.resize(total);
            for (int i = n - 1; i >= 0; --i)
                for (int k = 0; k < stencils[i].count; ++k)
                    incident[--vertices[stencils[i].vertices[k]].begin] = i;
            Field points;
            FreeMask mask;
            size_t pn = 0;
            for (auto& v : vertices) {
                points.push_back(p[v.fine]);
                array<bool, 3> row;
                for (int d = 0; d < 3; ++d) {
                    row[d] = !v.fixed[d];
                    if (row[d])
                        pn += v.end - v.begin;
                }
                mask.push_back(row);
            }
            Q1Blocks integrate = [&](const Q1Emit& emit) {
                quadrature([&](int i, int j, const auto& block) { emit(vertex_at_fine[i], vertex_at_fine[j], block); });
            };
            coarse = make_unique<Aggregation>(points, mask, integrate, coarsest_dofs);
            if (getenv("Q1_VERIFY")) {
                Field x(points.size()), y(points.size()), u(n), au(n);
                for (int seed = 1; seed <= 3; ++seed) {
                    for (size_t i = 0; i < x.size(); ++i)
                        for (int d = 0; d < 3; ++d)
                            x[i][d] = sin((3 * i + d) * 0.731 + seed) + cos((3 * i + d) * 1.127 - seed);
                    for (int i = 0; i < n; ++i)
                        Eigen::Map<V>(u[i].data()) = prolong_node(i, x);
                    stiffness(u, au);
                    auto expected = restrict(au);
                    coarse->multiply(x, y);
                    double error = 0, norm = 0;
                    for (size_t i = 0; i < x.size(); ++i) {
                        Eigen::Map<const V> v(expected[i].data());
                        norm += v.squaredNorm();
                        error += (v - Eigen::Map<const V>(y[i].data())).squaredNorm();
                    }
                    if (!(error <= numeric_limits<double>::epsilon() * norm))
                        throw runtime_error("Q1 Galerkin mismatch");
                }
            }
            stats = coarse->hierarchy();
            stats.insert(stats.begin(), LevelStats {0, 0, pn});
        }
        void update_residual(const Field& r, const Field& z) const
        {
            stiffness(z, residual);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                for (int d = 0; d < 3; ++d)
                    residual[i][d] = active[i][d] ? r[i][d] - residual[i][d] : 0.;
        }
        void apply(const Field& r, Field& z) const
        {
            // Reciprocal roots of W2(1-2t)/5, relative to Jacobi's 4/(3 theta).
            const double small = 1.5 * (1 - 1 / std::sqrt(5.));
            const double large = 3 - small;

#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(z.size()); ++i)
                Eigen::Map<V>(z[i].data()) = small * (smoother.weight(i) * Eigen::Map<const V>(r[i].data()));
            relax(r, z, large);
            update_residual(r, z);
            Field q(vertices.size());
            auto b = restrict(residual);
            coarse->apply(b, q);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data()) += prolong_node(i, q);
            relax(r, z, large);
            relax(r, z, small);
        }
        void relax(const Field& r, Field& z, double scale) const
        {
            update_residual(r, z);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data()) += scale * (smoother.weight(i) * Eigen::Map<const V>(residual[i].data()));
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points, const std::vector<int>& order,
        const std::vector<Element<2>>& elements, const FreeMask& free,
        const std::function<void(const Field&, Field&)>& apply, const Blocks& blocks, const Q1Blocks& quadrature,
        int coarsest_dofs)
        : data(std::make_unique<Data>(points, order, elements, free, apply, blocks, quadrature, coarsest_dofs))
    {
    }
    const std::vector<LevelStats>& Preconditioner::hierarchy() const { return data->stats; }
    Preconditioner::~Preconditioner() = default;
    void Preconditioner::multiply(const Field& x, Field& y) const { data->stiffness(x, y); }
    void Preconditioner::apply(const Field& r, Field& z) const { data->apply(r, z); }
}
