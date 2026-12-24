#include "preconditioner.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace thermo::detail {
    // Minimize group count plus loss from merging across a Q2 period.
    // Check the other phase on the better of the two sides. An exterior
    // face has no additional overlap. Reflecting the axis preserves costs.
    static int partition_axis(const std::vector<double>& q, std::vector<int>& label)
    {
        using namespace std;
        const int n = q.size();
        vector<double> best(n + 1, INFINITY);
        vector<int> next(n);
        best[n] = 0;
        // One Q2 period can end at a boundary with one extra node.
        auto loss = [&](int i) {
            double left = i > 0 ? q[i - 1] : 0, right = i + 3 < n ? q[i + 1] : 0;
            double u = max(q[i], min(left, right));
            return u >= 1 ? INFINITY : -log1p(-u);
        };
        for (int i = n - 2; i >= 0; --i) {
            best[i] = 1 + best[i + 2];
            next[i] = i + 2;
            if (i + 3 > n)
                continue;
            double three = 1 + loss(i) + best[i + 3];
            if (i + 3 == n || three < best[i]) {
                best[i] = three;
                next[i] = i + 3;
            }
            if (i + 4 <= n && (i == 0 || i + 4 == n)) {
                double four = 1 + loss(i) + loss(i + 1) + best[i + 4];
                if (four < best[i]) {
                    best[i] = four;
                    next[i] = i + 4;
                }
            }
        }
        label.resize(n);
        if (n == 1)
            next[0] = 1;
        int ng = 0;
        for (int i = 0; i < n; i = next[i])
            fill(label.begin() + i, label.begin() + next[i], ng++);
        return ng;
    }

    using Field = std::vector<Vec>;
    struct Preconditioner::Data {
        using Mul = std::function<void(const Field&, Field&)>;
        using V = Eigen::Vector3d;
        using M = Eigen::Matrix3d;
        using F = Eigen::Matrix3f;
        using EV = Eigen::VectorXd;
        using S = Eigen::SparseMatrix<double>;
        static constexpr int modes = 6;
        struct Node {
            Eigen::Matrix<float, 3, modes> w;
        };
        struct Edge {
            int lo = -1;
            F L = F::Zero();
        };
        struct Pair {
            int row, hi, dim;
        };
        struct Group {
            Index cell;
            int off = 0, k = 0;
            std::vector<int> nodes;
        };
        std::vector<F> inv;
        std::vector<int> order;
        std::vector<Edge> factor;
        std::vector<Node> nodes;
        std::vector<Group> groups;
        int nc = 0;
        struct Factor : Eigen::SimplicialLDLT<S> {
            Eigen::Index entries() const { return m_matrix.nonZeros() + rows(); }
        } chol;
        using R = Eigen::SparseMatrix<double, Eigen::RowMajor>;
        R fa;
        S p2;
        struct Level {
            S A, P;
            std::vector<Group> blocks;
            std::vector<Eigen::MatrixXd> D;
        };
        std::vector<Level> levels;
        EV cycle(int l, const EV& b) const
        {
            if (l == int(levels.size()))
                return chol.solve(b);
            auto& h = levels[l];
            EV x = EV::Zero(b.size()), r = b;
            auto sweep = [&](bool rev) {
                for (int t = 0; t < int(h.blocks.size()); ++t) {
                    int i = rev ? h.blocks.size() - 1 - t : t;
                    auto& g = h.blocks[i];
                    EV d = h.D[i] * r.segment(g.off, g.k);
                    x.segment(g.off, g.k) += d;
                    for (int j = 0; j < g.k; ++j)
                        for (S::InnerIterator it(h.A, g.off + j); it; ++it)
                            r[it.row()] -= it.value() * d[j];
                }
            };

            sweep(false);
            x += h.P * cycle(l + 1, h.P.transpose() * r);
            r = b - h.A * x;
            sweep(true);
            return x;
        }
        std::vector<std::array<int, 3>> child;
        mutable Field work;
        void smooth(const Field& r, Field& z) const
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i) {
                V t = Eigen::Map<const V>(r[i].data());
                const auto& b = factor[i];
                if (b.lo >= 0)
                    t.noalias() -= b.L.cast<double>() * Eigen::Map<const V>(r[b.lo].data());
                Eigen::Map<V>(z[i].data()) = inv[i].cast<double>() * t;
            }
        }
        Data(const std::vector<Vec>& p, const std::vector<Index>& a, Index nn, const FreeMask& free,
            const Blocks& blocks, const Mul& A)
        {
            using namespace std;
            const int n = p.size();
            Index ng;
            auto off = [](Index a, Index n) { return a[0] + n[0] * (a[1] + n[1] * a[2]); };
            auto clip = [](Index a, Index n) {
                for (int d = 0; d < 3; d++)
                    if (a[d] < 0 || a[d] >= n[d])
                        return false;
                return true;
            };
            vector<int> layout(nn[0] * nn[1] * nn[2], -1), gl;
            work.resize(n);
            nodes.resize(n);
            vector<array<Edge, 3>> e(n);
            factor.resize(n);
            inv.resize(n);
            vector<M> D(n, M::Zero());
            for (int i = 0; i < n; ++i) {
                layout[off(a[i], nn)] = i;
            }
            for (int i : layout)
                if (i >= 0)
                    order.push_back(i);
            blocks([&](int i, int j, int d, const array<Vec, 3>& B) {
                if (i != j)
                    e[i][d].lo = j;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        if (free[i][r] && free[j][c]) {
                            if (i == j)
                                D[i](r, c) += B[r][c];
                            else
                                e[i][d].L(r, c) += float(B[r][c]);
                        }
            });
            Field x(n), y(n);
            array<vector<int>, 3> label;
            for (int d = 0; d < 3; ++d) {
                int N = nn[d];
                vector<double> cost(N), count(N);

                for (int i : order) {
                    auto b = a[i];
                    b[d] += 2;
                    if (!clip(b, nn))
                        continue;
                    int j = layout[off(b, nn)];
                    if (j < 0)
                        continue;
                    double q = D[i].squaredNorm() + D[j].squaredNorm();
                    if (q > 0) {
                        cost[a[i][d]] += (D[i] - D[j]).squaredNorm() / q;
                        count[a[i][d]]++;
                    }
                }
                for (int t = 0; t < N; ++t)
                    if (count[t])
                        cost[t] /= count[t];
                ng[d] = partition_axis(cost, label[d]);
            }
            gl.assign(ng[0] * ng[1] * ng[2], -1);
            for (int i = 0; i < n; i++) {
                Index g;
                for (int d = 0; d < 3; d++)
                    g[d] = label[d][a[i][d]];
                int& id = gl[off(g, ng)];
                if (id < 0) {
                    id = groups.size();
                    groups.emplace_back();
                    groups.back().cell = g;
                }
                groups[id].nodes.push_back(i);
            }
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
                double best = 0;
                M reduction = M::Zero();
                for (const auto& ed : e[i])
                    if (ed.lo >= 0) {
                        M Aij = ed.L.cast<double>(), B = Aij * D[ed.lo], R = B * Aij.transpose();
                        double score = (m * R).trace();
                        if (score > best) {
                            best = score;
                            factor[i].lo = ed.lo;
                            factor[i].L = B.cast<float>();
                            reduction = R;
                        }
                    }
                D[i] = m; // predecessor diagonal inverses only; not a global sparse matrix
                Eigen::LLT<M> sl(h - reduction);
                if (sl.info() != Eigen::Success)
                    throw runtime_error("fine aFSAI principal block not SPD");
                M sc = sl.solve(M::Identity());
                for (int k = 0; k < 3; k++)
                    if (!free[i][k])
                        sc.row(k).setZero(), sc.col(k).setZero();
                inv[i] = sc.cast<float>();
            }
            decltype(e)().swap(e);
            child.resize(n, {-1, -1, -1});
            for (int i : order)
                if (factor[i].lo >= 0) {
                    for (int& j : child[factor[i].lo])
                        if (j < 0) {
                            j = i;
                            break;
                        }
                }
            vector<M>().swap(D);
            for (auto& g : groups) {
                V mean = V::Zero();
                for (int i : g.nodes)
                    mean += Eigen::Map<const V>(p[i].data());
                mean /= g.nodes.size();
                for (int i : g.nodes) {
                    auto& w = nodes[i].w;
                    w.setZero();
                    w.leftCols<3>() = F::Identity();
                    V d = Eigen::Map<const V>(p[i].data()) - mean;
                    w(1, 3) = -d[2];
                    w(2, 3) = d[1];
                    w(0, 4) = d[2];
                    w(2, 4) = -d[0];
                    w(0, 5) = -d[1];
                    w(1, 5) = d[0];
                    for (int k = 0; k < 3; k++)
                        if (!free[i][k])
                            w.row(k).setZero();
                }
            }
            for (auto& g : groups) {
                int k = 0;
                for (int m = 0; m < modes; m++) {
                    double n0 = 0;
                    for (int i : g.nodes)
                        n0 += nodes[i].w.col(m).squaredNorm();
                    if (!n0)
                        continue;
                    for (int j = 0; j < k; j++) {
                        double c = 0;
                        for (int i : g.nodes)
                            c += nodes[i].w.col(m).dot(nodes[i].w.col(j));
                        for (int i : g.nodes)
                            nodes[i].w.col(m) -= float(c) * nodes[i].w.col(j);
                    }
                    double n1 = 0;
                    for (int i : g.nodes)
                        n1 += nodes[i].w.col(m).squaredNorm();
                    if (n1 <= Eigen::NumTraits<float>::epsilon() * Eigen::NumTraits<float>::epsilon() * n0)
                        continue;
                    for (int i : g.nodes)
                        nodes[i].w.col(k) = (nodes[i].w.col(m) / float(std::sqrt(n1))).eval();
                    k++;
                }
                g.k = k;
                g.off = nc;
                nc += k;
            }
            Eigen::VectorXi capacity = Eigen::VectorXi::Zero(nc);
            for (auto& g : groups) {
                int larger = 0;
                for (int zz = -1; zz <= 1; zz++)
                    for (int yy = -1; yy <= 1; yy++)
                        for (int xx = -1; xx <= 1; xx++) {
                            Index h {g.cell[0] + xx, g.cell[1] + yy, g.cell[2] + zz};
                            if (!clip(h, ng))
                                continue;
                            int j = gl[off(h, ng)];
                            if (j >= 0 && groups[j].off > g.off)
                                larger += groups[j].k;
                        }
                for (int k = 0; k < g.k; k++)
                    capacity[g.off + k] = larger + g.k - k;
            }
            S H(nc, nc);
            H.reserve(capacity);

            // Block acyclic coloring for a one-ring hexahedral coarse graph.
            // The 26 neighbor offsets have distinct scores -13..-1, 1..13.
            // For any distinct color pair each vertex has at most two neighbors.
            // A nonbacktracking pair of steps translates by a fixed nonzero vector,
            // so its component on a finite non-periodic grid is a path, never a cycle.
            auto ac = [](Index a) { return (a[0] + 3 * a[1] + 9 * a[2]) % 14; };
            std::array<std::vector<int>, 14> sets;
            std::array<std::vector<std::pair<int, int>>, 14 * 14> pairs;
            for (int j = 0; j < int(groups.size()); j++) {
                auto& g = groups[j];
                int c = ac(g.cell);
                sets[c].push_back(j);
                for (int z = -1; z <= 1; z++)
                    for (int y = -1; y <= 1; y++)
                        for (int x = -1; x <= 1; x++) {
                            Index t {g.cell[0] + x, g.cell[1] + y, g.cell[2] + z};
                            if (!clip(t, ng))
                                continue;
                            int h = gl[off(t, ng)];
                            if (h <= j)
                                continue;
                            int d = ac(t);
                            if (c == d)
                                throw runtime_error("bad color");
                            pairs[14 * min(c, d) + max(c, d)].emplace_back(j, h);
                        }
            }
            {
                std::vector<EV> resp(14 * modes);
                for (int c = 0; c < 14; c++)
                    for (int k = 0; k < modes; k++) {
                        EV& b = resp[c * modes + k];
                        b = EV::Zero(nc);
                        if (sets[c].empty())
                            continue;
                        fill(x.begin(), x.end(), Vec {});
                        for (int j : sets[c])
                            if (k < groups[j].k)
                                for (int i : groups[j].nodes)
                                    Eigen::Map<V>(x[i].data()) = nodes[i].w.col(k).cast<double>();
                        A(x, y);
                        restrict(y, b);
                        for (int j : sets[c]) {
                            auto& g = groups[j];
                            if (k >= g.k)
                                continue;
                            for (int i = k; i < g.k; i++)
                                if (b[g.off + i] != 0)
                                    H.coeffRef(g.off + i, g.off + k) = b[g.off + i];
                        }
                    }
                std::vector<int> degree(groups.size()), other(groups.size()), queue;
                for (auto& es : pairs) {
                    if (es.empty())
                        continue;
                    for (auto [i, j] : es) {
                        ++degree[i];
                        ++degree[j];
                        other[i] ^= j;
                        other[j] ^= i;
                    }
                    queue.clear();
                    for (auto [i, j] : es) {
                        if (degree[i] == 1)
                            queue.push_back(i);
                        if (degree[j] == 1)
                            queue.push_back(j);
                    }
                    size_t done = 0;
                    while (!queue.empty()) {
                        int i = queue.back();
                        queue.pop_back();
                        if (!degree[i])
                            continue;
                        int j = other[i];
                        auto& g = groups[i];
                        auto& h = groups[j];
                        int a = ac(g.cell), b = ac(h.cell);
                        for (int l = 0; l < g.k; l++)
                            for (int k = 0; k < h.k; k++) {
                                int row = g.off + l, col = h.off + k;
                                double val = resp[b * modes + k][row];
                                resp[a * modes + l][col] -= val;
                                if (val != 0)
                                    H.coeffRef(max(row, col), min(row, col)) = val;
                            }
                        ++done;
                        degree[i] = 0;
                        other[i] = 0;
                        other[j] ^= i;
                        if (--degree[j] == 1)
                            queue.push_back(j);
                    }
                    if (done != es.size())
                        throw runtime_error("coarse coloring cycle");
                }
            }
            H.makeCompressed();
            H.data().squeeze();
            EV dd = H.diagonal().array().sqrt();
            H.makeCompressed();
            Field().swap(x);
            Field().swap(y);

            // Second algebraic level: span the same six masked rigid motions over groups of groups.
            // T is obtained by restricting these modes into the first-level orthonormal basis,
            // not by interpolating vertex values. No local elasticity problem is solved.
            std::map<Index, std::vector<int>> ag2;
            for (int i = 0; i < int(groups.size()); i++) {
                auto a = groups[i].cell;
                for (int& j : a)
                    j /= 2;
                ag2[a].push_back(i);
            }
            std::vector<Eigen::Triplet<double>> ts;
            ts.reserve(6 * nc);

            vector<Group> ag;
            vector<Eigen::MatrixXd> B;
            int n2 = 0;
            for (auto& [key, jj] : ag2) {
                Eigen::Vector3d mid = V::Zero();
                int np = 0, sz = 0;
                for (int j : jj) {
                    sz += groups[j].k;
                    for (int i : groups[j].nodes) {
                        mid += Eigen::Map<const V>(p[i].data());
                        np++;
                    }
                }
                if (sz == 0)
                    continue;
                mid /= np;
                Eigen::MatrixXd raw = Eigen::MatrixXd::Zero(sz, 6);
                int pos = 0;
                for (int j : jj) {
                    auto& g = groups[j];
                    for (int i : g.nodes) {
                        V d = Eigen::Map<const V>(p[i].data()) - mid;
                        Eigen::Matrix<double, 3, 6> r = Eigen::Matrix<double, 3, 6>::Zero();
                        r.leftCols<3>() = M::Identity();
                        r(1, 3) = -d[2];
                        r(2, 3) = d[1];
                        r(0, 4) = d[2];
                        r(2, 4) = -d[0];
                        r(0, 5) = -d[1];
                        r(1, 5) = d[0];
                        for (int k = 0; k < 3; k++)
                            if (!free[i][k])
                                r.row(k).setZero();
                        raw.middleRows(pos, g.k).noalias() += nodes[i].w.leftCols(g.k).cast<double>().transpose() * r;
                    }
                    pos += g.k;
                }
                const auto orig = raw;
                for (int k = 0; k < 6; k++)
                    if (raw.col(k).norm())
                        raw.col(k).normalize();
                Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(raw);

                int rank = qr.rank();
                Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(sz, rank);
                pos = 0;
                for (int j : jj) {
                    auto& g = groups[j];
                    for (int k = 0; k < rank; k++)
                        for (int l = 0; l < g.k; l++)
                            ts.emplace_back(g.off + l, n2 + k, Q(pos + l, k));
                    pos += g.k;
                }
                {
                    ag.push_back({key, n2, rank, {}});
                    Eigen::MatrixXd shift = Eigen::MatrixXd::Identity(6, 6);
                    shift.block<3, 3>(0, 3) << 0, mid[2], -mid[1], -mid[2], 0, mid[0], mid[1], -mid[0], 0;
                    B.push_back(Q.transpose() * orig * shift);
                }
                n2 += rank;
            }
            p2.resize(nc, n2);
            p2.setFromTriplets(ts.begin(), ts.end());
            std::vector<Eigen::Triplet<double>>().swap(ts);
            S h2;
            {
                S t = H.selfadjointView<Eigen::Lower>() * p2;
                h2 = p2.transpose() * t;
                h2.makeCompressed();
            }
            const auto budget = h2.nonZeros();
            for (;;) {
                chol.analyzePattern(h2);
                if (chol.entries() <= budget)
                    break;
                levels.emplace_back();
                auto& h = levels.back();
                h.A.swap(h2);
                h.blocks.swap(ag);
                map<Index, vector<int>> parents;
                for (int i = 0; i < int(h.blocks.size()); i++) {
                    auto& g = h.blocks[i];

                    Eigen::MatrixXd d = h.A.block(g.off, g.off, g.k, g.k);
                    h.D.push_back(d.llt().solve(Eigen::MatrixXd::Identity(g.k, g.k)));
                }
                vector<tuple<double, int, int>> edges;
                vector<int> own(h.A.rows());
                for (int i = 0; i < h.blocks.size(); ++i) {
                    auto& g = h.blocks[i];
                    fill_n(own.begin() + g.off, g.k, i);
                    int previous = -1;
                    for (int c = g.off; c < g.off + g.k; c++)
                        for (S::InnerIterator it(h.A, c); it; ++it) {
                            if (it.row() >= g.off)
                                continue;
                            int j = own[it.row()];
                            auto& b = h.blocks[j];
                            if (c != g.off || j == previous)
                                continue;
                            previous = j;
                            Eigen::MatrixXd x = h.A.block(b.off, g.off, b.k, g.k);
                            double w = (h.D[j] * x * h.D[i] * x.transpose()).trace() / min(g.k, b.k);
                            if (w > 0)
                                edges.emplace_back(-w, j, i);
                        }
                }
                if (edges.empty()) {
                    h.A.swap(h2);
                    levels.pop_back();
                    break;
                }
                sort(edges.begin(), edges.end());
                vector<bool> used(h.blocks.size());
                for (auto [w, i, j] : edges)
                    if (!used[i] && !used[j]) {
                        parents[h.blocks[i].cell] = {i, j};
                        used[i] = used[j] = true;
                    }
                for (int i = 0; i < used.size(); i++)
                    if (!used[i])
                        parents[h.blocks[i].cell] = {i};
                vector<Eigen::MatrixXd> next;
                int n = 0;
                ts.clear();
                for (auto& [key, list] : parents) {
                    int sz = 0;
                    for (int i : list)
                        sz += h.blocks[i].k;
                    Eigen::MatrixXd raw(sz, 6);
                    int j = 0;
                    for (int i : list) {
                        raw.middleRows(j, B[i].rows()) = B[i];
                        j += B[i].rows();
                    }
                    Eigen::MatrixXd scaled = raw;
                    for (int k = 0; k < 6; k++)
                        scaled.col(k).normalize();
                    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(scaled);
                    int k = qr.rank();
                    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(sz, k);
                    next.push_back(Q.transpose() * raw);
                    ag.push_back({key, n, k, {}});
                    j = 0;
                    for (int i : list) {
                        auto& g = h.blocks[i];
                        for (int u = 0; u < g.k; u++, j++)
                            for (int v = 0; v < k; v++)
                                ts.emplace_back(g.off + u, n + v, Q(j, v));
                    }
                    n += k;
                }
                if (n >= h.A.rows()) {
                    h.A.swap(h2);
                    levels.pop_back();
                    break;
                }
                B.swap(next);
                h.P.resize(h.A.rows(), n);
                h.P.setFromTriplets(ts.begin(), ts.end());
                S tmp = h.A * h.P;
                h2 = h.P.transpose() * tmp;
            }
            chol.factorize(h2);
            if (chol.info() != Eigen::Success || (chol.vectorD().array() <= 0).any())
                throw std::runtime_error("supercoarse not SPD");

            // Row i of the factor (block i = k selected rigid-motion coordinates)
            // is the last k rows of chol(H[J,J])^{-1} on J = chosen predecessors + i.
            // Hence G is invertible as a block lower triangular matrix, and G^tG SPD.
            using W = std::array<double, 27>;
            std::vector<W> weight(groups.size(), W {});
            std::vector<int> owner(nc);
            for (int g = 0; g < int(groups.size()); g++)
                for (int j = 0; j < groups[g].k; j++)
                    owner[groups[g].off + j] = g;
            auto code = [](const Index& v, const Index& w) {
                return (1 + v[0] - w[0]) + 3 * (1 + v[1] - w[1]) + 9 * (1 + v[2] - w[2]);
            };
            EV invdiag = dd.cwiseInverse();
            for (int j = 0; j < H.outerSize(); j++)
                for (S::InnerIterator t(H, j); t; ++t) {
                    int i = t.row(), g = owner[i], h = owner[j];
                    if (g == h)
                        continue;
                    double u = t.value() * invdiag[i] * invdiag[j];
                    weight[g][code(groups[h].cell, groups[g].cell)] += u * u;
                }
            constexpr int per = 1;
            fa.resize(nc, nc);
            fa.reserve(Eigen::VectorXi::Constant(nc, modes * (per + 1)));
            for (int g = 0; g < int(groups.size()); g++) {
                auto& G = groups[g];
                if (!G.k)
                    continue;
                std::vector<std::pair<double, int>> edges;
                for (int dz = -1; dz <= 1; dz++)
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            Index h {G.cell[0] + dx, G.cell[1] + dy, G.cell[2] + dz};
                            if (!clip(h, ng))
                                continue;
                            int j = gl[off(h, ng)];
                            if (j < 0 || j >= g || !groups[j].k)
                                continue;
                            double w = weight[g][code(h, G.cell)];
                            if (w > 0)
                                edges.emplace_back(-w, j);
                        }
                std::sort(edges.begin(), edges.end());
                if (int(edges.size()) > per)
                    edges.resize(per);
                std::vector<int> jj;
                for (auto [w, h] : edges)
                    for (int k = 0; k < groups[h].k; k++)
                        jj.push_back(groups[h].off + k);
                std::sort(jj.begin(), jj.end());
                int begin = jj.size();
                for (int k = 0; k < G.k; k++)
                    jj.push_back(G.off + k);
                int sz = jj.size();
                Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(sz, sz);
                for (int i = 0; i < sz; i++)
                    for (int j = 0; j <= i; j++)
                        gram(i, j) = H.coeff(jj[i], jj[j]);
                Eigen::LLT<Eigen::MatrixXd> L(gram);
                if (L.info() != Eigen::Success)
                    throw runtime_error("true coarse principal submatrix not SPD");
                // W = inv(L)^t [0;I]; only selected rows of inv(L) are needed.
                Eigen::MatrixXd last = Eigen::MatrixXd::Zero(sz, G.k);
                last.bottomRows(G.k).setIdentity();
                L.matrixU().solveInPlace(last);
                for (int i = 0; i < G.k; i++)
                    for (int j = 0; j <= begin + i; j++)
                        if (last(j, i) != 0)
                            fa.insert(G.off + i, jj[j]) = last(j, i);
            }
            fa.makeCompressed();
            fa.data().squeeze();
        }

        void restrict(const Field& r, EV& b) const
        {
            b.setZero();
#pragma omp parallel for schedule(static)
            for (int j = 0; j < (int)groups.size(); j++) {
                auto& g = groups[j];
                auto bb = b.segment(g.off, g.k);
                for (int i : g.nodes)
                    bb.noalias()
                        += nodes[i].w.leftCols(g.k).transpose().cast<double>() * Eigen::Map<const V>(r[i].data());
            }
        }
        void apply(const Field& r, Field& z) const
        {
            EV b(nc);
            restrict(r, b);
            EV bb = p2.transpose() * b;
            EV qq = cycle(0, bb);
            EV q = (fa.transpose() * (fa * b)) + (p2 * qq);
            auto& y = work;
            smooth(r, y);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < int(groups.size()); ++j) {
                auto& g = groups[j];
                auto t = q.segment(g.off, g.k);
                for (int i : g.nodes) {
                    V v = Eigen::Map<const V>(y[i].data());
                    for (int k : child[i]) {
                        if (k < 0)
                            break;
                        v.noalias() -= factor[k].L.cast<double>().transpose() * Eigen::Map<const V>(y[k].data());
                    }
                    v.noalias() += nodes[i].w.leftCols(g.k).cast<double>() * t;
                    Eigen::Map<V>(z[i].data()) = v;
                }
            }
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points, const std::vector<Index>& logical_nodes,
        Index extent, const FreeMask& free, const Blocks& blocks,
        const std::function<void(const Field&, Field&)>& apply)
        : data(std::make_unique<Data>(points, logical_nodes, extent, free, blocks, apply))
    {
    }

    Preconditioner::~Preconditioner() = default;

    void Preconditioner::apply(const Field& r, Field& z) const { data->apply(r, z); }
}
