#pragma once
#include "block_jacobi.hpp"
#include "fine_level.hpp"
#include <Eigen/Sparse>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace thermo::detail::sa {
    using namespace std;
    using Six = Eigen::Matrix<double, 6, 6>;
    using Sparse = Eigen::SparseMatrix<double>;
    template <int N> using FieldN = vector<array<double, N>>;
    template <int N> using Modes = Eigen::Matrix<double, N, 6>;
    template <int N> using VecN = Eigen::Matrix<double, N, 1>;
    template <int N> struct Entry {
        int j;
        Modes<N> a;
    };
    template <int N> using Rows = vector<vector<Entry<N>>>;
    struct Edge {
        int j;
        double w;
    };
    using Graph = vector<vector<Edge>>;

    // Greedy MIS in G^2 (first level) or G. Attach by strongest eligible edge.
    inline vector<int> aggregate(const Graph& g, bool square, int& count)
    {
        int n = g.size();
        vector<int> id(n, -1);
        vector<char> covered(n);
        count = 0;
        for (int i = 0; i < n; i++)
            if (!covered[i] && !g[i].empty()) {
                id[i] = count++;
                covered[i] = 1;
                for (auto e : g[i]) {
                    covered[e.j] = 1;
                    if (square)
                        for (auto f : g[e.j])
                            covered[f.j] = 1;
                }
            }
        for (int pass = 0; pass < (square ? 2 : 1); pass++) {
            auto old = id;
            for (int i = 0; i < n; i++)
                if (id[i] < 0) {
                    double best = 0;
                    for (auto e : g[i])
                        if (old[e.j] >= 0 && e.w > best) {
                            best = e.w;
                            id[i] = old[e.j];
                        }
                }
        }
        return id;
    }
    struct Coarse {
        Rows<6> A;
        vector<int> rank;
        void apply(const FieldN<6>& x, FieldN<6>& y) const
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(A.size()); i++) {
                VecN<6> sum = VecN<6>::Zero();
                for (auto& e : A[i])
                    sum.noalias() += e.a * Eigen::Map<const VecN<6>>(x[e.j].data());
                Eigen::Map<VecN<6>>(y[i].data()) = sum;
            }
        }
    };
    template <int N> struct Transfer {
        Rows<N> p;
        unique_ptr<JacobiBlocks<N>> jac;
        vector<vector<pair<int, int>>> columns;
        template <class Visit>
        vector<Six> build(Visit visit, vector<Modes<N>>& B, const vector<int>& rank, Coarse& next)
        {
            using W = Modes<N>;
            int n = B.size(), m = 0;
            vector<int> id;
            {
                Graph graph(n);
                vector<double> diag(n);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; i++)
                    if (rank[i]) {
                        visit(i, [&](int j, const auto& a) {
                            if (!rank[j])
                                return;
                            if (i == j)
                                diag[i] = a.norm();
                            else
                                graph[i].push_back({j, a.norm()});
                        });
                    }
                for (int i = 0; i < n; i++) {
                    auto& row = graph[i];
                    for (auto& e : row)
                        e.w /= sqrt(diag[i] * diag[e.j]);
                    erase_if(row, [](Edge e) { return e.w < 0.025; });
                }
                id = aggregate(graph, N == 3, m);
                for (int i = 0; i < n; i++)
                    if (rank[i] && id[i] < 0)
                        id[i] = m++;
            }
            // Local rank sets active columns. Fixed-size blocks pad unused slots with zeros.
            vector<Six> R(m, Six::Zero());
            next.rank.resize(m);
            {
                vector<vector<int>> members(m);
                for (int i = 0; i < n; i++)
                    if (id[i] >= 0)
                        members[id[i]].push_back(i);
#pragma omp parallel for schedule(dynamic, 64)
                for (int c = 0; c < m; c++) {
                    auto& nodes = members[c];
                    Eigen::MatrixXd X(N * nodes.size(), 6);
                    int k = 0;
                    for (int i : nodes) {
                        X.middleRows(k, N) = B[i];
                        k += N;
                    }
                    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(X);
                    qr.setThreshold(sqrt(numeric_limits<double>::epsilon()));
                    int r = next.rank[c] = qr.rank();
                    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(k, r);
                    R[c].topRows(r).noalias() = Q.transpose() * X;
                    k = 0;
                    for (int i : nodes) {
                        B[i].setZero();
                        B[i].leftCols(r) = Q.middleRows(k, N);
                        k += N;
                    }
                }
            }
            // P = T - omega D^{-1} A T. T occupies B until this pass ends.
            p.resize(n);
#pragma omp parallel
            {
                vector<int> pos(m, -1);
                vector<Entry<N>> tmp;
#pragma omp for schedule(static)
                for (int i = 0; i < n; i++)
                    if (id[i] >= 0) {
                        tmp.clear();
                        visit(i, [&](int j, const auto& a) {
                            int c = id[j];
                            if (c < 0)
                                return;
                            if (pos[c] < 0) {
                                pos[c] = tmp.size();
                                tmp.push_back({c, W::Zero()});
                            }
                            tmp[pos[c]].a.noalias() += a * B[j];
                        });
                        const auto d = jac->weight(i);
                        p[i].reserve(tmp.size());
                        for (auto& e : tmp) {
                            W v = -d * e.a;
                            if (e.j == id[i])
                                v += B[i];
                            // Remove roundoff in constrained rows of the local QR basis.
                            if (rank[i] < N)
                                for (int component = 0; component < N; ++component)
                                    if (d(component, component) == 0)
                                        v.row(component).setZero();
                            p[i].push_back({e.j, v});
                            pos[e.j] = -1;
                        }
                    }
            }
            vector<W>().swap(B);
            columns.resize(m);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < int(p[i].size()); j++)
                    columns[p[i][j].j].push_back({i, j});
            // Form one column of A^T P at a time. Combine shared neighbors before
            // multiplying by their prolongation rows, without materializing AP.
            next.A.resize(m);
#pragma omp parallel
            {
                vector<int> pos(m, -1);
                vector<Entry<6>> tmp;
                vector<int> slot(n, -1);
                vector<Entry<N>> column;
#pragma omp for schedule(dynamic, 16)
                for (int c = 0; c < m; c++) {
                    tmp.clear();
                    column.clear();
                    for (auto [i, k] : columns[c]) {
                        auto& w = p[i][k].a;
                        visit(i, [&](int j, const auto& a) {
                            if (id[j] < 0)
                                return;
                            if (slot[j] < 0) {
                                slot[j] = column.size();
                                column.push_back({j, W::Zero()});
                            }
                            column[slot[j]].a.noalias() += a.transpose() * w;
                        });
                    }
                    for (auto& [j, t] : column) {
                        slot[j] = -1;
                        for (auto& e : p[j]) {
                            if (pos[e.j] < 0) {
                                pos[e.j] = tmp.size();
                                tmp.push_back({e.j, Six::Zero()});
                            }
                            tmp[pos[e.j]].a.noalias() += t.transpose() * e.a;
                        }
                    }
                    for (auto& e : tmp)
                        pos[e.j] = -1;
                    sort(tmp.begin(), tmp.end(), [](auto& a, auto& b) { return a.j < b.j; });
                    next.A[c] = tmp;
                }
            }
            for (int i = 0; i < m; ++i)
                for (auto& e : next.A[i])
                    if (e.j == i)
                        e.a = (0.5 * (e.a + e.a.transpose())).eval();
            return R;
        }
        template <class Op, class Solve> void cycle(const FieldN<N>& b, FieldN<N>& x, Op op, Solve recurse) const
        {
            int n = p.size();
            FieldN<N> r(n);
            auto residual = [&]() {
                op(x, r);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < N; j++)
                        r[i][j] = b[i][j] - r[i][j];
            };
            jac->apply(b, x);
            residual();
            FieldN<6> rhs(columns.size()), u(columns.size());
#pragma omp parallel for schedule(static)
            for (int c = 0; c < int(columns.size()); c++) {
                VecN<6> z = VecN<6>::Zero();
                for (auto [i, k] : columns[c])
                    z.noalias() += p[i][k].a.transpose() * Eigen::Map<const VecN<N>>(r[i].data());
                Eigen::Map<VecN<6>>(rhs[c].data()) = z;
            }
            recurse(rhs, u);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) {
                Eigen::Map<VecN<N>> z(x[i].data());
                for (auto& e : p[i])
                    z.noalias() += e.a * Eigen::Map<const VecN<6>>(u[e.j].data());
            }
            residual();
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                Eigen::Map<VecN<N>>(x[i].data()) += jac->weight(i) * Eigen::Map<const VecN<N>>(r[i].data());
        }
    };
    struct Hierarchy {
        Transfer<3> top;
        struct Inner {
            Coarse h;
            Transfer<6> t;
        };
        vector<Inner> levels;
        decltype(FineLevel::apply) multiply;
        Eigen::SimplicialLDLT<Sparse> chol;
        vector<int> off;
        size_t direct_nnz = 0;
        template <class Elements> Hierarchy(
            const FieldN<3>& points, const Elements& elements, const FreeMask& free, const FineLevel& fine, int limit)
            : multiply(fine.apply)
        {
            const int n = points.size();
            auto& element_row = fine.linear_row;
            vector<array<int, 8>> stars(n);
            for (auto& s : stars)
                s.fill(-1);
            for (int k = 0; k < int(elements.size()); ++k)
                for (int a = 0; a < 8; ++a) {
                    int g = elements[k].nodes[a];
                    if (g >= 0)
                        stars[g][a] = k;
                }
            using Block = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
            auto visit = [&](int i, auto&& consume) {
                array<int, 27> ids;
                ids.fill(-1);
                array<Block, 27> vals;
                for (int a = 0; a < 8; ++a) {
                    const int k = stars[i][a];
                    if (k < 0)
                        continue;
                    ElementRow row;
                    element_row(k, a, row);
                    for (int b = 0; b < 8; ++b) {
                        const int j = elements[k].nodes[b];
                        if (j < 0)
                            continue;
                        const int t = neighbor_slots[a][b];
                        Eigen::Map<const Block> block(row[b][0].data());
                        if (ids[t] < 0)
                            vals[t] = block;
                        else
                            vals[t] += block;
                        ids[t] = j;
                    }
                }
                for (int t = 0; t < 27; ++t)
                    if (ids[t] >= 0)
                        consume(ids[t], vals[t]);
            };
            setup(points, free, fine.blocks, limit, visit);
        }

        template <class Visit>
        Hierarchy(const FieldN<3>& points, const FreeMask& free, const FineLevel& fine, int limit, Visit visit)
            : multiply(fine.apply)
        {
            setup(points, free, fine.blocks, limit, visit);
        }

    private:
        template <class Visit>
        void setup(const FieldN<3>& points, const FreeMask& free, const Blocks& blocks, int limit, Visit visit)
        {
            const int n = points.size();
            vector<int> rank(n);
            for (int i = 0; i < n; i++) {
                rank[i] = free[i][0] + free[i][1] + free[i][2];
            }
            {
                FieldN<3> r(n), q(n);
                top.jac = make_unique<JacobiBlocks<3>>(free, blocks, multiply, r, q);
            }
            Coarse current;
            vector<Six> modes;
            {
                vector<Modes<3>> B(n);
                for (int i = 0; i < n; i++) {
                    auto [x, y, z] = points[i];
                    B[i] << 1, 0, 0, 0, z, -y, 0, 1, 0, -z, 0, x, 0, 0, 1, y, -x, 0;
                    for (int d = 0; d < 3; ++d)
                        if (!free[i][d])
                            B[i].row(d).setZero();
                }
                modes = top.build(visit, B, rank, current);
            }
            if (current.A.empty())
                throw runtime_error("empty aggregate space");
            int prev = n * 3;
            for (;;) {
                int m = current.A.size();
                off.assign(m + 1, 0);
                for (int i = 0; i < m; i++)
                    off[i + 1] = off[i] + current.rank[i];
                if (off.back() <= limit)
                    break;
                if (off.back() >= prev)
                    throw runtime_error("stalled aggregation");
                prev = off.back();
                auto& l = levels.emplace_back();
                l.h = std::move(current);
                current = {};
                {
                    vector<array<bool, 6>> mask(m);
                    for (int i = 0; i < m; i++)
                        fill_n(mask[i].begin(), l.h.rank[i], true);
                    FieldN<6> r(m), q(m);
                    auto blocks = [&](auto emit) {
                        for (int i = 0; i < m; i++)
                            for (auto& e : l.h.A[i])
                                if (e.j == i) {
                                    array<array<double, 6>, 6> d;
                                    for (int k = 0; k < 6; k++)
                                        for (int j = 0; j < 6; j++)
                                            d[k][j] = e.a(k, j);
                                    emit(i, d);
                                }
                    };
                    l.t.jac
                        = make_unique<JacobiBlocks<6>>(mask, blocks, [&](auto& x, auto& y) { l.h.apply(x, y); }, r, q);
                }
                modes = l.t.build(
                    [&](int i, auto consume) {
                        for (auto& e : l.h.A[i])
                            consume(e.j, e.a);
                    },
                    modes, l.h.rank, current);
            }
            Sparse H(off.back(), off.back());
            vector<Eigen::Triplet<double>> entries;
            for (int i = 0; i < int(current.A.size()); i++)
                for (auto& e : current.A[i])
                    for (int d = 0; d < current.rank[i]; d++)
                        for (int k = 0; k < current.rank[e.j]; k++)
                            if (off[i] + d >= off[e.j] + k)
                                entries.emplace_back(off[i] + d, off[e.j] + k, e.a(d, k));
            H.setFromTriplets(entries.begin(), entries.end());
            direct_nnz = 2 * H.nonZeros() - H.rows();
            chol.compute(H);
            if (chol.info() != Eigen::Success || chol.vectorD().minCoeff() <= 0)
                throw runtime_error("coarse LDLT failed");
        }
        void solve(int k, const FieldN<6>& b, FieldN<6>& x) const
        {
            if (k == int(levels.size())) {
                Eigen::VectorXd rhs(off.back());
                for (int i = 0; i < int(b.size()); i++)
                    copy_n(b[i].data(), off[i + 1] - off[i], rhs.data() + off[i]);
                Eigen::VectorXd y = chol.solve(rhs);
                for (int i = 0; i < int(x.size()); i++)
                    copy_n(y.data() + off[i], off[i + 1] - off[i], x[i].data());
            }
            else {
                auto& l = levels[k];
                l.t.cycle(
                    b, x, [&](auto& v, auto& u) { l.h.apply(v, u); }, [&](auto& v, auto& u) { solve(k + 1, v, u); });
            }
        }

    public:
        void apply(const FieldN<3>& r, FieldN<3>& z) const
        {
            top.cycle(r, z, cref(multiply), [&](auto& v, auto& u) { solve(0, v, u); });
        }
    };
} // namespace thermo::detail::sa
