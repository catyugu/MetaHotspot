#include "preconditioner.hpp"
#include "block_jacobi.hpp"
#include "smoothed_aggregation.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace thermo::detail {
    using Field = std::vector<Vec>;
    struct Preconditioner::Data {
        using V = Eigen::Vector3d;
        using M = Eigen::Matrix3d;
        using EV = Eigen::VectorXd;
        using S = Eigen::SparseMatrix<double>;
        using Mul = std::function<void(const Field&, Field&)>;
        struct Group {
            V position;
            int off, k, mask;
        };
        struct Vertex {
            int begin = 0, end = 0;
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
            struct Entry {
                M a;
                int row;
            };
            std::vector<Entry> lower;
            std::vector<int> ptr;
        };
        S linearP; // Rectangular transfer only; no fine Q1 stiffness.
        std::vector<Vertex> vertices;
        std::vector<Stencil> stencils;
        std::vector<int> incident;
        int nc = 0;
        std::vector<Level> levels;
        Eigen::SimplicialLDLT<S> chol;
        static void prepare(Level& h)
        {
            std::vector<int> end(h.A.rows());
            for (auto& g : h.blocks) {
                M block = M::Identity();
                block.topLeftCorner(g.k, g.k) = h.A.block(g.off, g.off, g.k, g.k);
                M d = block.selfadjointView<Eigen::Lower>();
                Eigen::LLT<M> ll(d);
                if (ll.info() != Eigen::Success)
                    throw std::runtime_error("nonpositive coarse block");
                h.D.push_back(ll.solve(M::Identity()));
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
        // Symmetric block Gauss-Seidel around a recursive Galerkin correction.
        EV cycle(int l, const EV& b) const
        {
            if (l == int(levels.size()))
                return chol.solve(b);
            const auto& h = levels[l];
            const int n = h.blocks.size();
            std::vector<V> y(n, V::Zero()), r(n), c(n, V::Zero());
            for (int i = 0; i < n; ++i) {
                auto g = h.blocks[i];
                for (int j = 0; j < g.k; ++j)
                    y[i][j] += b[g.off + j];
                r[i].setZero();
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
                r[i] = (h.D[i] * r[i]).eval();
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
                for (int j = p.begin; j < p.end; ++j) {
                    int i = incident[j];
                    b.noalias() += Eigen::Map<const V>(r[i].data()) / stencils[i].count;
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
        struct Link {
            int j;
            double w;
        };
        inline static const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
        static void coarsen(Level& h, std::vector<Group>& next)
        {
            const int n = h.blocks.size();
            // Compare couplings per unit length inside each compatible displacement subspace.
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
                        if (j == i || h.blocks[j].mask != g.mask)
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
                    const double distance = (h.blocks[i].position - h.blocks[j].position).norm();
                    w = std::sqrt(w / (diag[i] * diag[j])) / distance;
                    graph[j].push_back({i, w});
                    best[i] = std::max(best[i], w);
                    best[j] = std::max(best[j], w);
                }
            }
            h.P = interpolation(h.blocks, graph, best, next);
            if (!h.P.cols())
                throw std::runtime_error("AMG cannot reduce this graph with rigid interpolation");
        }
        static S interpolation(const std::vector<Group>& groups, std::vector<std::vector<Link>>& graph,
            const std::vector<double>& best, std::vector<Group>& next)
        {
            const int n = groups.size(), rows = groups.back().off + groups.back().k;
            constexpr double theta = 0.25;
            std::vector<int> id(n, -1);
            struct Bond {
                int i, j;
                M p;
            };
            std::vector<Bond> bonds;
            // Greedy coarse selection relative to each row's strongest compatible neighbor.
            // Only interpolate between matching sets of free displacement components.
            for (int i = 0; i < n; ++i) {
                if (std::none_of(graph[i].begin(), graph[i].end(),
                        [&](Link e) { return id[e.j] >= 0 && e.w >= theta * best[i]; }))
                    id[i] = 0;
            }
            for (int i = 0; i < n; ++i)
                if (id[i] < 0) {
                    auto& row = graph[i];
                    std::erase_if(row, [&](Link e) { return id[e.j] < 0; });
                    auto r = [&](Link e) -> V { return groups[e.j].position - groups[i].position; };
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
                        if (groups[i].k == 3)
                            id[i] = 0;
                        else
                            bonds.push_back({i, row.front().j, M::Identity()});
                        continue;
                    }
                    // Compressed coordinates coincide for equal masks. Scalar weights
                    // reproduce admissible translations without mixing constrained components.
                    if (groups[i].k < 3) {
                        double sum = 0;
                        for (size_t k = 0; k < used; ++k)
                            sum += row[k].w / r(row[k]).norm();
                        for (size_t k = 0; k < used; ++k)
                            bonds.push_back({i, row[k].j, (row[k].w / r(row[k]).norm() / sum) * M::Identity()});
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
                    const auto& g = groups[i];
                    id[i] = count;
                    next.push_back({g.position, count, g.k, g.mask});
                    count += g.k;
                }
            if (count == rows)
                return {};
            std::vector<Eigen::Triplet<double>> ts;
            ts.reserve(3 * rows);
            for (int i = 0; i < n; ++i) {
                auto g = groups[i];
                if (id[i] >= 0)
                    for (int d = 0; d < g.k; ++d)
                        ts.emplace_back(g.off + d, id[i] + d, 1.);
            }
            for (const auto& [i, j, B] : bonds)
                for (int r = 0; r < groups[i].k; ++r)
                    for (int c = 0; c < groups[i].k; ++c)
                        if (std::abs(B(r, c)) > tol)
                            ts.emplace_back(groups[i].off + r, id[j] + c, B(r, c));
            S transfer(rows, count);
            transfer.setFromTriplets(ts.begin(), ts.end());
            return transfer;
        }

        Mul stiffness;
        const FreeMask& active;
        mutable Field residual, correction;
        BlockJacobi smoother;
        Data(const std::vector<Vec>& p, const std::vector<int>& order, const std::vector<Element>& elements,
            const FreeMask& free, const Q1Blocks& quadrature, const FineLevel& top, int coarsest_dofs)
            : stiffness(top.apply)
            , active(free)
            , residual(p.size())
            , correction(p.size())
            , smoother(free, top.blocks, stiffness, residual, correction)
        {
            build_coarse_space(p, order, elements, quadrature, top.linear_row, coarsest_dofs);
        }

        void build_coarse_space(const Field& p, const std::vector<int>& order, const std::vector<Element>& elements,
            const Q1Blocks& quadrature, const Q1Row& linear_row, int coarsest_dofs)
        {
            using namespace std;
            const int n = p.size();
            const auto& local_corners = linear_row ? linear_corners : corners;
            vector<int> vertex_at_fine(n, -1);
            for (const auto& e : elements)
                for (int a : local_corners)
                    vertex_at_fine[e.nodes[a]] = 0;
            for (int i : order)
                if (vertex_at_fine[i] == 0) {
                    vertex_at_fine[i] = int(vertices.size());
                    vertices.push_back({0, 0, i, {}});
                }
            if (!linear_row) {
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
                                if (!active[i][c])
                                    vertices[v].dof[c] = -1;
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
            }
            else {
                for (auto& v : vertices)
                    for (int d = 0; d < 3; ++d)
                        if (!active[v.fine][d])
                            v.dof[d] = -1;
            }
            vector<Group> ag;
            for (auto& g : vertices) {
                int start = nc;
                for (int& j : g.dof)
                    if (j >= 0)
                        j = nc++;
                int k = nc - start;
                if (!k)
                    continue;
                ag.push_back({Eigen::Map<const V>(p[g.fine].data()), start, k,
                    (g.dof[0] >= 0) + 2 * (g.dof[1] >= 0) + 4 * (g.dof[2] >= 0)});
            }
            if (nc == 0)
                return;
            if (linear_row) {
                build_linear_space(ag, elements, linear_row, coarsest_dofs);
                return;
            }
            // Q2 p-coarsens onto the constrained Q1 vertices.
            // At most eight hexahedra meet at a Cartesian vertex.
            struct Star {
                array<int, 8> cells;
                int count = 0;
            };
            vector<Star> stars(vertices.size());
            for (int k = 0; k < int(elements.size()); ++k)
                for (int a : local_corners) {
                    auto& star = stars[vertex_at_fine[elements[k].nodes[a]]];
                    star.cells[star.count++] = k;
                }
            size_t nnz = 0;
            auto columns = [&](auto fn) {
                vector<int> ids;
                for (const auto& v : vertices) {
                    ids.clear();
                    const auto& star = stars[vertex_at_fine[v.fine]];
                    for (int k : std::span(star.cells).first(star.count))
                        for (int a : local_corners)
                            for (int d : vertices[vertex_at_fine[elements[k].nodes[a]]].dof)
                                if (d >= 0)
                                    ids.push_back(d);
                    sort(ids.begin(), ids.end());
                    ids.erase(unique(ids.begin(), ids.end()), ids.end());
                    for (int c : v.dof)
                        if (c >= 0)
                            fn(c, lower_bound(ids.begin(), ids.end(), c), ids.end());
                }
            };
            columns([&](int, auto begin, auto end) { nnz += end - begin; });
            S H(nc, nc);
            H.reserve(nnz);
            columns([&](int c, auto begin, auto end) {
                H.startVec(c);
                for (auto j = begin; j != end; ++j)
                    H.insertBack(*j, c) = 0.;
            });
            H.finalize();
            atomic<bool> missing_entry = false;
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
                                if (k == end || *k != row) {
                                    missing_entry.store(true);
                                    return;
                                }
                                H.valuePtr()[k - H.innerIndexPtr()] += b[r][c];
                            }
            });
            if (missing_entry.load())
                throw logic_error("Incomplete Q1 sparsity pattern");
            H.prune([](int, int, double v) { return v != 0.; });
            H.makeCompressed();
            H.data().squeeze();
            vector<Star>().swap(stars);
            build_hierarchy(std::move(H), std::move(ag), coarsest_dofs);
        }

        // Streaming Q1 Galerkin. For a Cartesian vertex the action of its element star has
        // at most 27 block entries. Only this temporary row is materialized, never a fine A.
        void build_linear_space(const std::vector<Group>& fine, const std::vector<Element>& elements,
            const Q1Row& element_row, int coarsest_dofs)
        {
            using namespace std;
            const int n = fine.size();
            vector<int> group_at(active.size(), -1), owner(nc), component(nc);
            for (const auto& v : vertices) {
                int g = -1;
                for (int d = 0; d < 3; ++d)
                    if (v.dof[d] >= 0) {
                        if (g < 0)
                            g = int(lower_bound(fine.begin(), fine.end(), v.dof[d], [](const Group& b, int off) {
                                return b.off < off;
                            }) - fine.begin());
                        owner[v.dof[d]] = group_at[v.fine] = g;
                        component[v.dof[d]] = d;
                    }
            }
            vector<array<int, 8>> stars(n);
            for (auto& s : stars)
                s.fill(-1);
            for (int k = 0; k < int(elements.size()); ++k)
                for (int a = 0; a < 8; ++a) {
                    int g = group_at[elements[k].nodes[a]];
                    if (g >= 0)
                        stars[g][a] = k;
                }
            static constexpr auto offsets = [] {
                array<array<int, 8>, 8> offsets {};
                for (int a = 0; a < 8; ++a)
                    for (int b = 0; b < 8; ++b) {
                        int slot = 0, radix = 1;
                        for (int d = 0; d < 3; ++d, radix *= 3)
                            slot += radix * (1 + ((b >> d) & 1) - ((a >> d) & 1));
                        offsets[a][b] = slot;
                    }
                return offsets;
            }();
            using Block = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
            auto visit = [&](int i, bool numeric, auto&& consume) {
                array<int, 27> ids;
                ids.fill(-1);
                array<Block, 27> vals;
                for (int a = 0; a < 8; ++a) {
                    const int k = stars[i][a];
                    if (k < 0)
                        continue;
                    ElementRow row;
                    if (numeric)
                        element_row(k, a, row);
                    for (int b = 0; b < 8; ++b) {
                        const int j = group_at[elements[k].nodes[b]];
                        if (j < 0)
                            continue;
                        const int t = offsets[a][b];
                        if (numeric) {
                            Eigen::Map<const Block> block(row[b][0].data());
                            if (ids[t] < 0)
                                vals[t] = block;
                            else
                                vals[t] += block;
                        }
                        ids[t] = j;
                    }
                }
                for (int t = 0; t < 27; ++t)
                    if (ids[t] >= 0)
                        consume(ids[t], vals[t]);
            };
            vector<Group> coarse;
            {
                vector<vector<Link>> graph(n);
                vector<double> diag(n), best(n);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) {
                    const int mask = fine[i].mask;
                    visit(i, true, [&](int j, const Block& a) {
                        if (i == j) {
                            for (int d = 0; d < 3; ++d)
                                if (mask & (1 << d))
                                    diag[i] += a(d, d);
                        }
                        else if (mask == fine[j].mask) {
                            double w = 0.;
                            for (int d = 0; d < 3; ++d)
                                if (mask & (1 << d))
                                    for (int e = 0; e < 3; ++e)
                                        if (mask & (1 << e))
                                            w += a(d, e) * a(d, e);
                            if (w > 0.)
                                graph[i].push_back({j, w});
                        }
                    });
                    sort(graph[i].begin(), graph[i].end(), [](Link a, Link b) { return a.j < b.j; });
                }
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i)
                    for (auto& [j, w] : graph[i]) {
                        w = sqrt(w / (diag[i] * diag[j])) / (fine[i].position - fine[j].position).norm();
                        best[i] = max(best[i], w);
                    }
                linearP = interpolation(fine, graph, best, coarse);
                if (!linearP.cols()) {
                    // A constraint mask can leave every free vertex isolated. Do not
                    // quietly accept stalled coarsening above the normal terminal size.
                    if (nc > coarsest_dofs)
                        throw runtime_error("AMG cannot reduce this graph with rigid interpolation");
                    nc = 0; // Tiny system: use the positive block Jacobi only; never assemble the fine matrix.
                    return;
                }
            }
            // W_i,c maps the compressed components of coarse node c to physical components at i.
            struct W {
                int j;
                M b;
            };
            vector<vector<W>> weights(n);
            vector<vector<int>> support(coarse.size());
            for (int c = 0; c < int(coarse.size()); ++c)
                for (int d = 0; d < coarse[c].k; ++d)
                    for (S::InnerIterator t(linearP, coarse[c].off + d); t; ++t) {
                        int i = owner[t.row()];
                        auto& w = weights[i];
                        if (w.empty() || w.back().j != c) {
                            support[c].push_back(i);
                            w.push_back({c, M::Zero()});
                        }
                        w.back().b(component[t.row()], d) = t.value();
                    }
            vector<vector<int>> pattern(coarse.size());
#pragma omp parallel
            {
                vector<int> seen(coarse.size(), -1);
#pragma omp for schedule(static)
                for (int c = 0; c < int(coarse.size()); ++c) {
                    auto& ids = pattern[c];
                    for (int i : support[c])
                        visit(i, false, [&](int j, const Block&) {
                            for (const auto& w : weights[j])
                                if (w.j >= c && seen[w.j] != c) {
                                    seen[w.j] = c;
                                    ids.push_back(w.j);
                                }
                        });
                    sort(ids.begin(), ids.end());
                }
            }
            S H(linearP.cols(), linearP.cols());
            size_t nnz = 0;
            for (int c = 0; c < int(coarse.size()); ++c)
                for (int d = 0; d < coarse[c].k; ++d)
                    for (int j : pattern[c])
                        nnz += coarse[j].k - (j == c ? d : 0);
            H.reserve(nnz);
            for (int c = 0; c < int(coarse.size()); ++c)
                for (int d = 0; d < coarse[c].k; ++d) {
                    H.startVec(coarse[c].off + d);
                    for (int j : pattern[c])
                        for (int e = (c == j ? d : 0); e < coarse[j].k; ++e)
                            H.insertBack(coarse[j].off + e, coarse[c].off + d) = 0.;
                }
            H.finalize();
            // Each thread owns whole coarse columns. This avoids overlapping element
            // writes, atomics, a global AP intermediate, and a mesh-sized triplet list.
#pragma omp parallel
            {
                vector<int> pos(coarse.size());
                vector<M> column;
#pragma omp for schedule(static)
                for (int c = 0; c < int(coarse.size()); ++c) {
                    auto& ids = pattern[c];
                    column.assign(ids.size(), M::Zero());
                    for (int t = 0; t < int(ids.size()); ++t)
                        pos[ids[t]] = t;
                    for (int i : support[c]) {
                        const auto& wi
                            = find_if(weights[i].begin(), weights[i].end(), [&](const W& w) { return w.j == c; })->b;
                        visit(i, true, [&](int j, const Block& a) {
                            const M aik = a.transpose() * wi;
                            for (const auto& w : weights[j])
                                if (w.j >= c)
                                    column[pos[w.j]].noalias() += w.b.transpose() * aik;
                        });
                    }
                    for (int d = 0; d < coarse[c].k; ++d) {
                        int offset = H.outerIndexPtr()[coarse[c].off + d];
                        for (int t = 0; t < int(ids.size()); ++t)
                            for (int e = (ids[t] == c ? d : 0); e < coarse[ids[t]].k; ++e)
                                H.valuePtr()[offset++] = column[t](e, d);
                    }
                }
            }
            H.prune([](int, int, double v) { return v != 0.; });
            H.makeCompressed();
            H.data().squeeze();
            vector<array<int, 8>>().swap(stars);
            vector<vector<int>>().swap(pattern);
            vector<vector<W>>().swap(weights);
            vector<vector<int>>().swap(support);
            build_hierarchy(std::move(H), std::move(coarse), coarsest_dofs);
        }

        void build_hierarchy(S H, std::vector<Group> ag, int coarsest_dofs)
        {
            using namespace std;
            while (H.rows() > coarsest_dofs) {
                auto& h = levels.emplace_back();
                h.A.swap(H);
                h.blocks.swap(ag);
                coarsen(h, ag);
                // A = L + L^T with a split diagonal. Never materialize the full fine matrix.
                h.A.diagonal() *= .5;
                S half = h.P.transpose() * (h.A * h.P);
                h.A.diagonal() *= 2;
                H = half + S(half.transpose());
                H.prune([](int r, int c, double v) { return r >= c && v != 0.; });
                H.makeCompressed();
                H.data().squeeze();
                prepare(h);
            }
            chol.compute(H);
            if (chol.info() != Eigen::Success || (chol.vectorD().array() <= 0).any())
                throw runtime_error("singular coarse stiffness, check displacement constraints");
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
            smoother.apply(r, z);
            if (!nc)
                return;
            update_residual(r, z);
            if (linearP.rows()) {
                EV packed(linearP.rows());
                for (const auto& v : vertices)
                    for (int d = 0; d < 3; ++d)
                        if (v.dof[d] >= 0)
                            packed[v.dof[d]] = residual[v.fine][d];
                packed = linearP * cycle(0, linearP.transpose() * packed);
                for (const auto& v : vertices)
                    for (int d = 0; d < 3; ++d)
                        if (v.dof[d] >= 0)
                            z[v.fine][d] += packed[v.dof[d]];
            }
            else {
                const EV q = cycle(0, restrict(residual));
#pragma omp parallel for schedule(static)
                for (int i = 0; i < int(r.size()); ++i)
                    Eigen::Map<V>(z[i].data()) += prolong_node(i, q);
            }

            update_residual(r, z);
            smoother.apply(residual, correction);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data()) += Eigen::Map<const V>(correction[i].data());
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points, const std::vector<int>& order,
        const std::vector<Element>& elements, const FreeMask& free, const Q1Blocks& quadrature, const FineLevel& top,
        int coarsest_dofs)
    {
        // Mixed masks need the component-aware interpolation of the original hierarchy.
        if (top.linear_row && std::all_of(free.begin(), free.end(), [](auto f) {
                return f[0] == f[1] && f[1] == f[2];
            }) && std::count_if(free.begin(), free.end(), [](auto f) { return f[0]; }) * 3 > coarsest_dofs) {
            aggregation = std::make_unique<sa::Hierarchy>(points, elements, free, top, coarsest_dofs);
        } else {
            data = std::make_unique<Data>(points, order, elements, free, quadrature, top, coarsest_dofs);
        }
    }
    Preconditioner::~Preconditioner() = default;
    void Preconditioner::apply(const Field& r, Field& z) const {
        if (aggregation)
            aggregation->apply(r, z);
        else
            data->apply(r, z);
    }
}

