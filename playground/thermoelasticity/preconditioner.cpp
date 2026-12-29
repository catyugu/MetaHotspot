#include "preconditioner.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace thermo::detail {
    using Field = std::vector<Vec>;
    struct Preconditioner::Data {
        using V = Eigen::Vector3d;
        using M = Eigen::Matrix3d;
        using F = Eigen::Matrix3f;
        using EV = Eigen::VectorXd;
        using S = Eigen::SparseMatrix<double>;
        using Mul = std::function<void(const Field&, Field&)>;
        struct Edge {
            int lo = -1;
            F L = F::Zero();
        };
        struct Group {
            V position;
            int off, k;
        };
        struct Vertex {
            Index cell;
            int fine;
            std::array<int, 3> dof;
        };
        struct Stencil {
            std::array<int, 8> vertices;
            int count = 0;
        };
        struct Level {
            S A, P; // A is one scalar lower triangle, including lower diagonal blocks.
            std::vector<Group> blocks;
            std::vector<M> D;
            double omega = 1;
            struct Entry {
                M a;
                int row;
            };
            std::vector<Entry> lower;
            std::vector<int> ptr;
        };
        std::vector<F> inv;
        std::vector<std::array<Edge, 3>> factor;
        std::vector<std::array<int, 3>> child;
        mutable Field work, tmp;
        std::vector<Vertex> vertices;
        std::vector<Stencil> stencils;
        std::vector<int> layout;
        Index fine;
        int nc = 0;
        std::vector<Level> levels;
        std::vector<LevelStats> stats;
        Eigen::SimplicialLDLT<S> chol;
        static int off(Index a, Index n) { return a[0] + n[0] * (a[1] + n[1] * a[2]); }
        static bool inside(Index a, Index n)
        {
            for (int d = 0; d < 3; ++d)
                if (a[d] < 0 || a[d] >= n[d])
                    return false;
            return true;
        }
        static void prepare(Level& h)
        {
            h.omega = getenv("SOR") ? atof(getenv("SOR")) : 1.;
            if (!(h.omega > 0 && h.omega < 2))
                throw std::invalid_argument("invalid omega");
            std::vector<int> end(h.A.rows());
            for (auto& g : h.blocks) {
                M block = M::Identity();
                block.topLeftCorner(g.k, g.k) = h.A.block(g.off, g.off, g.k, g.k);
                M d = block.selfadjointView<Eigen::Lower>();
                Eigen::LLT<M> ll(d);
                if (ll.info() != Eigen::Success)
                    throw std::runtime_error("nonpositive coarse block");
                h.D.push_back(h.omega * ll.solve(M::Identity()));
                for (int i = g.off; i < g.off + g.k; ++i)
                    end[i] = g.off + g.k;
            }
            std::vector<int> owner(end.size()), pos(h.blocks.size(), -1);
            for (int i = 0; i < int(h.blocks.size()); ++i) {
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    owner[g.off + j] = i;
            }
            h.lower.reserve(h.A.nonZeros() / 9);
            for (auto g : h.blocks) {
                int start = h.lower.size();
                h.ptr.push_back(start);
                for (int j = 0; j < g.k; ++j)
                    for (S::InnerIterator a(h.A, g.off + j); a; ++a)
                        if (a.row() >= g.off + g.k) {
                            int t = owner[a.row()];
                            if (pos[t] < start) {
                                pos[t] = h.lower.size();
                                h.lower.push_back({M::Zero(), t});
                            }
                            h.lower[pos[t]].a(a.row() - h.blocks[t].off, j) = a.value();
                        }
            }
            h.ptr.push_back(h.lower.size());
            S().swap(h.A);
        }
        EV cycle(int l, const EV& b) const
        {
            if (l == int(levels.size()))
                return chol.solve(b);
            const auto& h = levels[l];
            const int n = h.blocks.size();
            std::vector<V> y(n, V::Zero()), r(n), c(n, V::Zero());
            double d = 1 - h.omega;
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    y[i][j] += b[g.off + j];
                r[i] = d * y[i];
                y[i] = (h.D[i] * y[i]).eval();
                for (int k = h.ptr[i]; k < h.ptr[i + 1]; ++k) {
                    auto& e = h.lower[k];
                    y[e.row].noalias() -= e.a * y[i];
                }
            }
            EV v(b.size());
            for (int i = 0; i < n; ++i) {
                for (int k = h.ptr[i]; k < h.ptr[i + 1]; ++k) {
                    auto& e = h.lower[k];
                    r[i].noalias() -= e.a.transpose() * y[e.row];
                }
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    v[g.off + j] = r[i][j];
            }
            v = h.P * cycle(l + 1, h.P.transpose() * v);
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    c[i][j] = v[g.off + j];
                for (int k = h.ptr[i]; k < h.ptr[i + 1]; ++k) {
                    auto& e = h.lower[k];
                    r[e.row].noalias() -= e.a * c[i];
                }
            }
            for (int i = n - 1; i >= 0; --i) {
                for (int k = h.ptr[i]; k < h.ptr[i + 1]; ++k) {
                    auto& e = h.lower[k];
                    r[i].noalias() -= e.a.transpose() * r[e.row];
                }
                r[i] = (d * c[i] + h.D[i] * r[i]).eval();
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    v[g.off + j] = y[i][j] + r[i][j];
            }
            return v;
        }
        EV restrict(const Field& r) const
        {
            EV q = EV::Zero(nc);
#pragma omp parallel for schedule(static)
            for (int v = 0; v < int(vertices.size()); ++v) {
                const auto& p = vertices[v];
                V b = V::Zero();
                Index a {2 * p.cell[0], 2 * p.cell[1], 2 * p.cell[2]};
                for (int z = -1; z <= 1; ++z)
                    for (int y = -1; y <= 1; ++y)
                        for (int x = -1; x <= 1; ++x) {
                            Index n {a[0] + x, a[1] + y, a[2] + z};
                            if (!inside(n, fine))
                                continue;
                            int i = layout[off(n, fine)];
                            if (i < 0)
                                continue;
                            double w = std::ldexp(1., -(abs(x) + abs(y) + abs(z)));
                            b.noalias() += w * Eigen::Map<const V>(r[i].data());
                        }
                for (int c = 0; c < 3; ++c)
                    if (p.dof[c] >= 0)
                        q[p.dof[c]] = b[c];
            }
            return q;
        }
        V prolong_node(int i, const EV& x) const
        {
            V y = V::Zero();
            const auto& s = stencils[i];
            for (int k = 0; k < s.count; ++k) {
                const auto& p = vertices[s.vertices[k]];
                for (int j = 0; j < 3; ++j)
                    if (p.dof[j] >= 0)
                        y[j] += x[p.dof[j]];
            }
            return y / s.count;
        }
        // N = L D^-1 for the strictly lower axial stencil. Apply
        // b - N x or its transpose counterpart, with distinct input and output.
        template <bool transpose> void sweep(const Field& b, const Field& x, Field& out) const
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(b.size()); ++i) {
                V t = Eigen::Map<const V>(b[i].data());
                for (int d = 0; d < 3; ++d) {
                    if constexpr (transpose) {
                        int j = child[i][d];
                        if (j >= 0)
                            t.noalias() -= factor[j][d].L.cast<double>().transpose() * Eigen::Map<const V>(x[j].data());
                    }
                    else {
                        const auto& e = factor[i][d];
                        if (e.lo >= 0)
                            t.noalias() -= e.L.cast<double>() * Eigen::Map<const V>(x[e.lo].data());
                    }
                }
                Eigen::Map<V>(out[i].data()) = t;
            }
        }
        struct Link {
            int j;
            double w;
        };
        inline static const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
        static void coarsen(Level& h, std::vector<Group>& next)
        {
            const int n = h.blocks.size();
            constexpr double theta = 0.25;
            // Block Frobenius norm scaled by the two diagonal traces.
            std::vector<std::vector<Link>> graph(n);
            std::vector<int> owner(h.A.rows()), pos(n, -1);
            std::vector<double> diag(n), best(n);
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                for (int d = 0; d < g.k; ++d) {
                    owner[g.off + d] = i;
                    diag[i] += h.A.coeff(g.off + d, g.off + d);
                }
            }
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                auto& row = graph[i];
                auto start = row.size();
                for (int d = 0; d < g.k; ++d)
                    for (S::InnerIterator a(h.A, g.off + d); a; ++a) {
                        int j = owner[a.row()];
                        if (j == i)
                            continue;
                        if (pos[j] < 0) {
                            pos[j] = int(row.size());
                            row.push_back({j, 0});
                        }
                        row[pos[j]].w += a.value() * a.value();
                    }
                for (auto k = start; k < row.size(); ++k) {
                    auto& [j, w] = row[k];
                    pos[j] = -1;
                    w = std::sqrt(w / (diag[i] * diag[j]));
                    graph[j].push_back({i, w});
                    best[i] = std::max(best[i], w);
                    best[j] = std::max(best[j], w);
                }
            }
            std::vector<int> id(n, -1);
            struct Bond {
                int i, j;
                M p;
            };
            std::vector<Bond> bonds;
            // Greedy maximal independent set on the symmetric strong graph.
            // Partly constrained blocks retain their own independent components.
            for (int i = 0; i < n; ++i) {
                if (h.blocks[i].k != 3 || std::none_of(graph[i].begin(), graph[i].end(), [&](Link e) {
                        return id[e.j] >= 0 && h.blocks[e.j].k == 3 && e.w >= theta * std::max(best[i], best[e.j]);
                    }))
                    id[i] = 0;
            }
            for (int i = 0; i < n; ++i)
                if (id[i] < 0) {
                    auto& row = graph[i];
                    std::erase_if(row, [&](Link e) { return id[e.j] < 0 || h.blocks[e.j].k != 3; });
                    auto r = [&](Link e) -> V { return h.blocks[e.j].position - h.blocks[i].position; };
                    auto strongest = std::max_element(row.begin(), row.end(), [](Link a, Link b) { return a.w < b.w; });
                    std::iter_swap(row.begin(), strongest);
                    // Pivoted modified Gram-Schmidt on unit secants from the strongest neighbor.
                    // Prefer strong directions that span the target projection without extrapolation.
                    M Q;
                    int rank = 0;
                    std::size_t used = 1;
                    const V origin = r(row.front());
                    V residual = origin;
                    while (used < row.size() && rank < Q.cols() && residual.norm() > tol * origin.norm()) {
                        auto pivot = row.end();
                        double score = 0;
                        for (auto it = row.begin() + used; it != row.end(); ++it) {
                            V v = r(*it) - origin;
                            const double scale = v.norm();
                            for (int k = 0; k < rank; ++k)
                                v -= Q.col(k).dot(v) * Q.col(k);
                            const double length = v.norm();
                            if (length <= tol * scale || r(*it).dot(residual) > tol * residual.squaredNorm())
                                continue;
                            const double value = -it->w * v.dot(residual) / scale;
                            if (value > score) {
                                score = value;
                                pivot = it;
                                Q.col(rank) = v / length;
                            }
                        }
                        if (pivot == row.end())
                            break;
                        std::iter_swap(row.begin() + used++, pivot);
                        residual -= Q.col(rank).dot(residual) * Q.col(rank);
                        ++rank;
                    }
                    if (!rank) {
                        id[i] = 0;
                        continue;
                    }
                    row.resize(used);
                    V m = V::Zero();
                    double sum = 0;
                    for (auto e : row) {
                        m += e.w * r(e);
                        sum += e.w;
                    }
                    m /= sum;
                    M C = M::Zero();
                    for (auto e : row) {
                        V d = r(e) - m;
                        C += (e.w / sum) * d * d.transpose();
                    }
                    auto cross = [](V d) {
                        M x;
                        x << 0, -d.z(), d.y(), d.z(), 0, -d.x(), -d.y(), d.x(), 0;
                        return x;
                    };
                    // A singular spin is harmless if the target displacement is identifiable.
                    M J = C.trace() * M::Identity() - C;
                    M R = -Eigen::FullPivLU<M>(J).setThreshold(tol).solve(cross(m)).transpose();
                    if (!((R * J - cross(m)).norm() <= tol * std::sqrt(C.trace()))) {
                        id[i] = 0;
                        continue;
                    }
                    for (auto e : row) {
                        M B = (e.w / sum) * (M::Identity() + R * cross(r(e) - m));
                        bonds.push_back({i, e.j, B});
                    }
                }
            int count = 0;
            for (int i = 0; i < n; ++i)
                if (id[i] >= 0) {
                    const auto& g = h.blocks[i];
                    id[i] = count;
                    next.push_back({g.position, count, g.k});
                    count += g.k;
                }
            if (count == h.A.rows())
                throw std::runtime_error("AMG cannot reduce this graph with rigid interpolation");
            std::vector<Eigen::Triplet<double>> ts;
            ts.reserve(3 * h.A.rows());
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                if (id[i] >= 0)
                    for (int d = 0; d < g.k; ++d)
                        ts.emplace_back(g.off + d, id[i] + d, 1.);
            }
            for (const auto& [i, j, B] : bonds)
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        if (std::abs(B(r, c)) > tol)
                            ts.emplace_back(h.blocks[i].off + r, id[j] + c, B(r, c));
            h.P.resize(h.A.rows(), count);
            h.P.setFromTriplets(ts.begin(), ts.end());
        }

        Mul stiffness;
        static constexpr double q2_omega = 2.0 / 3.0;
        FreeMask active;
        mutable Field residual, correction;
        Data(const std::vector<Vec>& p, const std::vector<Index>& a, Index nn, const FreeMask& free, const Mul& A,
            const Blocks& blocks, const Q1Blocks& quadrature, int coarsest_dofs)
            : fine(nn), stiffness(A), active(free), residual(p.size()), correction(p.size())
        {
            using namespace std;
            const int n = p.size();
            if (coarsest_dofs < 1)
                throw invalid_argument("coarsest_dofs must be positive");
            layout.assign(nn[0] * nn[1] * nn[2], -1);
            for (int i = 0; i < n; ++i)
                layout[off(a[i], nn)] = i;
            work.resize(n);
            tmp.resize(n);
            factor.resize(n);
            inv.resize(n);
            {
                vector<int> order;
                for (int i : layout)
                    if (i >= 0)
                        order.push_back(i);
                struct Coupling {
                    int lo = -1;
                    M L = M::Zero();
                };
                vector<array<Coupling, 3>> e(n);
                vector<M> D(n, M::Zero());
                blocks([&](int i, int j, int d, const array<Vec, 3>& b) {
                    bool reverse = d >= 0 && a[i][d] < a[j][d];
                    int hi = reverse ? j : i, lo = reverse ? i : j;
                    if (d >= 0)
                        e[hi][d].lo = lo;
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            if (free[i][r] && free[j][c]) {
                                if (d < 0)
                                    D[i](r, c) += b[r][c];
                                else if (reverse)
                                    e[hi][d].L(c, r) += b[r][c];
                                else
                                    e[hi][d].L(r, c) += b[r][c];
                            }
                });
                child.resize(n, {-1, -1, -1});
                for (int i : order) {
                    M h = .5 * (D[i] + D[i].transpose());
                    for (int k = 0; k < 3; k++)
                        if (!free[i][k])
                            h(k, k) = 1;
                    Eigen::LLT<M> llt(h);
                    if (llt.info() != Eigen::Success)
                        throw runtime_error("bad diag");
                    M m = llt.solve(M::Identity());
                    for (int k = 0; k < 3; k++)
                        if (!free[i][k])
                            m.row(k).setZero(), m.col(k).setZero();
                    D[i] = m;
                    inv[i] = m.cast<float>();
                    for (int d = 0; d < 3; ++d) {
                        const auto& ed = e[i][d];
                        if (ed.lo >= 0) {
                            factor[i][d] = {ed.lo, (ed.L * D[ed.lo]).cast<float>()};
                            child[ed.lo][d] = i;
                        }
                    }
                }
                vector<M>().swap(D);
            }
            Index coarse {(nn[0] + 1) / 2, (nn[1] + 1) / 2, (nn[2] + 1) / 2};
            vector<int> low(coarse[0] * coarse[1] * coarse[2], -1);
            for (int i : layout)
                if (i >= 0 && ((a[i][0] | a[i][1] | a[i][2]) & 1) == 0) {
                    Index g {a[i][0] / 2, a[i][1] / 2, a[i][2] / 2};
                    low[off(g, coarse)] = vertices.size();
                    vertices.push_back({g, i, {0, 0, 0}});
                }
            stencils.resize(n);
            for (int i = 0; i < n; ++i) {
                auto& s = stencils[i];
                Index g {a[i][0] / 2, a[i][1] / 2, a[i][2] / 2};
                for (int z = 0; z <= (a[i][2] & 1); ++z)
                    for (int y = 0; y <= (a[i][1] & 1); ++y)
                        for (int x = 0; x <= (a[i][0] & 1); ++x) {
                            Index j {g[0] + x, g[1] + y, g[2] + z};
                            if (!inside(j, coarse) || low[off(j, coarse)] < 0)
                                throw runtime_error("Q1 vertex missing");
                            int v = low[off(j, coarse)];
                            s.vertices[s.count++] = v;
                            for (int c = 0; c < 3; ++c)
                                if (!free[i][c])
                                    vertices[v].dof[c] = -1;
                        }
            }
            vector<Group> ag;
            vector<int> vertex_at_fine(n, -1);
            for (int v = 0; v < int(vertices.size()); ++v) {
                auto& g = vertices[v];
                int start = nc;
                vertex_at_fine[g.fine] = v;
                for (int& j : g.dof)
                    if (j >= 0)
                        j = nc++;
                int k = nc - start;
                if (!k)
                    continue;
                ag.push_back({Eigen::Map<const V>(p[g.fine].data()), start, k});
            }
            if (nc == 0)
                throw runtime_error("Q1 coarse space empty with current constraints");
            size_t nnz = 0;
            auto columns = [&](auto fn) {
                for (const auto& v : vertices) {
                    vector<int> ids;
                    const auto& g = v.cell;
                    for (int z = -1; z <= 1; ++z)
                        for (int y = -1; y <= 1; ++y)
                            for (int x = -1; x <= 1; ++x) {
                                Index a {g[0] + x, g[1] + y, g[2] + z};
                                if (!inside(a, coarse))
                                    continue;
                                int j = low[off(a, coarse)];
                                if (j < 0)
                                    continue;
                                for (int d : vertices[j].dof)
                                    if (d >= 0)
                                        ids.push_back(d);
                            }
                    // Lexicographic logical lattice walk above is precisely global dof order.
                    for (int c : v.dof)
                        if (c >= 0)
                            fn(c, lower_bound(ids.begin(), ids.end(), c), ids.end());
                }
            };
            columns([&](int c, auto begin, auto end) { nnz += end - begin; });
            S H(nc, nc);
            H.reserve(nnz);
            columns([&](int c, auto begin, auto end) {
                H.startVec(c);
                for (auto j = begin; j != end; ++j)
                    H.insertBack(*j, c) = 0.;
            });
            H.finalize();
            quadrature([&](int i, int j, const array<Vec, 3>& b) {
                const auto& u = vertices[vertex_at_fine[i]].dof;
                const auto& v = vertices[vertex_at_fine[j]].dof;
                for (int r = 0; r < 3; ++r)
                    if (u[r] >= 0)
                        for (int c = 0; c < 3; ++c)
                            if (v[c] >= 0) {
                                if (i == j && r < c)
                                    continue;
                                int row = max(u[r], v[c]), col = min(u[r], v[c]);
                                auto beg = H.innerIndexPtr() + H.outerIndexPtr()[col],
                                     end = H.innerIndexPtr() + H.outerIndexPtr()[col + 1];
                                auto k = lower_bound(beg, end, row);
                                if (k == end || *k != row)
                                    std::abort();
                                H.valuePtr()[k - H.innerIndexPtr()] += b[r][c];
                            }
            });
            H.prune([](int, int, double v) { return v != 0.; });
            H.makeCompressed();
            H.data().squeeze();
            vector<int>().swap(vertex_at_fine);
            if (std::getenv("Q1_VERIFY")) {
                Field u(n), r(n);
                for (int seed = 1; seed <= 3; ++seed) {
                    EV x(nc);
                    for (int i = 0; i < nc; ++i)
                        x[i] = sin(i * 0.731 + seed) + cos(i * 1.127 - seed);
                    for (int i = 0; i < n; ++i)
                        Eigen::Map<V>(u[i].data()) = prolong_node(i, x);
                    for (int i = 0; i < n; ++i)
                        for (int c = 0; c < 3; ++c)
                            if (!free[i][c] && u[i][c] != 0)
                                throw runtime_error("Q1 constraint failure");
                    A(u, r);
                    EV want = restrict(r), got = H.selfadjointView<Eigen::Lower>() * x;
                    double diff = (want - got).norm() / want.norm();
                    std::cerr << "Q1 Galerkin relative check " << diff << "\n";
                    if (diff > tol)
                        throw runtime_error("Q1 Galerkin mismatch");
                }
            }
            while (H.rows() > coarsest_dofs) {
                auto& h = levels.emplace_back();
                h.A.swap(H);
                h.blocks.swap(ag);
                coarsen(h, ag);
                stats.push_back({size_t(h.A.rows()), size_t(h.A.nonZeros()), size_t(h.P.nonZeros())});
                S product = h.A.selfadjointView<Eigen::Lower>() * h.P;
                H = h.P.transpose() * product;
                H.prune([](int r, int c, double v) { return r >= c && v != 0.; });
                H.makeCompressed();
                H.data().squeeze();
                prepare(h);
            }
            stats.push_back({size_t(H.rows()), 0, 0});
            chol.compute(H);
            if (chol.info() != Eigen::Success || (chol.vectorD().array() <= 0).any())
                throw runtime_error("coarsest not SPD");
        }
        void update_residual(const Field& r, const Field& z) const
        {
            stiffness(z, residual);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                for (int d = 0; d < 3; ++d)
                    residual[i][d] = active[i][d] ? r[i][d] - residual[i][d] : 0.;
        }
        void smooth(const Field& r, Field& z) const
        {
            // Damped symmetric Q2 relaxation, T = I - N + N^2.
            sweep<false>(r, r, tmp);
            sweep<false>(r, tmp, work);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i) {
                Eigen::Map<V> y(work[i].data());
                y = (q2_omega * inv[i].cast<double>() * y).eval();
            }
            sweep<true>(work, work, tmp);
            sweep<true>(work, tmp, z);
        }
        void apply(const Field& r, Field& z) const
        {
            smooth(r, z);
            update_residual(r, z);
            const EV q = cycle(0, restrict(residual));
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data()) += prolong_node(i, q);
            update_residual(r, z);
            smooth(residual, correction);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data()) += Eigen::Map<const V>(correction[i].data());
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points, const std::vector<Index>& logical_nodes,
        Index extent, const FreeMask& free, const std::function<void(const Field&, Field&)>& apply,
        const Blocks& blocks, const Q1Blocks& quadrature, int coarsest_dofs)
        : data(std::make_unique<Data>(points, logical_nodes, extent, free, apply, blocks, quadrature, coarsest_dofs))
    {
    }
    const std::vector<LevelStats>& Preconditioner::hierarchy() const { return data->stats; }
    Preconditioner::~Preconditioner() = default;
    void Preconditioner::apply(const Field& r, Field& z) const { data->apply(r, z); }
}
