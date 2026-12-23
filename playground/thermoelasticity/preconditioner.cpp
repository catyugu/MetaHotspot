#include "preconditioner.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <vector>
namespace thermo::detail {
    using Field = std::vector<Vec>;
    struct Preconditioner::Data {
        using Mul = std::function<void(const Field&, Field&, int)>;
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
        Eigen::SimplicialLDLT<S> chol;
        using R = Eigen::SparseMatrix<double, Eigen::RowMajor>;
        R fa;
        S p2;
        void smooth(const Field& r, Field& z) const
        {
            for (int i : order) {
                V t = Eigen::Map<const V>(r[i].data());
                const auto& b = factor[i];
                if (b.lo >= 0)
                    t.noalias() -= b.L.cast<double>() * Eigen::Map<const V>(r[b.lo].data());
                Eigen::Map<V>(z[i].data()) = inv[i].cast<double>() * t;
            }
            // Earlier rows have already propagated their own (unchanged) intermediate.
            for (int i : order) {
                const auto& b = factor[i];
                if (b.lo >= 0)
                    Eigen::Map<V>(z[b.lo].data()).noalias()
                        -= b.L.cast<double>().transpose() * Eigen::Map<const V>(z[i].data());
            }
        }
        Data(const std::vector<Vec>& p, const std::vector<Index>& a, Index nn, const FreeMask& free, const Mul& A)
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
            auto color = [](Index a) { return a[0] % 3 + 3 * (a[1] % 3 + 3 * (a[2] % 3)); };
            vector<int> layout(nn[0] * nn[1] * nn[2], -1), gl;
            array<vector<int>, 27> col;
            array<vector<Pair>, 27> read;
            nodes.resize(n);
            vector<array<Edge, 3>> e(n);
            factor.resize(n);
            inv.resize(n);
            vector<M> D(n, M::Zero());
            for (int i = 0; i < n; ++i) {
                layout[off(a[i], nn)] = i;
                col[color(a[i])].push_back(i);
            }
            for (int i : layout)
                if (i >= 0)
                    order.push_back(i);
            for (int i = 0; i < n; i++)
                for (int d = 0; d < 3; ++d)
                    if (a[i][d] % 2)
                        for (int t : {-1, 1}) {
                            auto b = a[i];
                            b[d] += t;
                            if (!clip(b, nn))
                                continue;
                            int j = layout[off(b, nn)];
                            if (j < 0)
                                continue;
                            int hi = t > 0 ? j : i, lo = t > 0 ? i : j;
                            e[hi][d].lo = lo;
                            read[color(b)].push_back({i, hi, d});
                        }
            Field x(n), y(n);
            for (int c = 0; c < 27; c++)
                for (int k = 0; k < 3; k++) {
                    fill(x.begin(), x.end(), Vec {});
                    for (int i : col[c])
                        if (free[i][k])
                            x[i][k] = 1;
                    A(x, y, k);
                    for (int i : col[c])
                        for (int v = 0; v < 3; v++)
                            if (free[i][v] && free[i][k])
                                D[i](v, k) = y[i][v];
                    for (auto [row, hi, d] : read[c]) {
                        auto& edge = e[hi][d];
                        int j = hi == row ? edge.lo : hi;
                        if (!free[j][k])
                            continue;
                        for (int v = 0; v < 3; v++)
                            if (free[row][v]) {
                                if (hi == row)
                                    edge.L(v, k) = y[row][v];
                                else
                                    edge.L(k, v) = y[row][v];
                            }
                    }
                }
            // Keep the branch's more conservative nodal coarsening on directions
            // in which parity-matched operator diagonal blocks change markedly.
            // No material labels, material comparisons, or geometric length are read.
            std::array<double, 3> rough {};
            std::vector<double> distance;
            distance.reserve(n);
            for (int d = 0; d < 3; d++) {
                distance.clear();
                for (int i : order) {
                    auto b = a[i];
                    b[d] += 2;
                    if (!clip(b, nn))
                        continue;
                    int j = layout[off(b, nn)];
                    if (j < 0)
                        continue;
                    const double norm = D[i].norm() + D[j].norm();
                    if (norm > 0)
                        distance.push_back((D[i] - D[j]).norm() / norm);
                }
                if (!distance.empty()) {
                    auto q = distance.begin() + 9 * distance.size() / 10;
                    std::nth_element(distance.begin(), q, distance.end());
                    rough[d] = *q;
                }
            }
            vector<double>().swap(distance);
            const double floor = *min_element(rough.begin(), rough.end());
            Index width;
            for (int d = 0; d < 3; d++) {
                width[d] = rough[d] > max(.16, 2. * floor) ? 2 : 3;
                ng[d] = max(1, nn[d] / width[d]);
            }
            gl.assign(ng[0] * ng[1] * ng[2], -1);
            for (int i = 0; i < n; i++) {
                Index g;
                for (int d = 0; d < 3; d++)
                    g[d] = min(ng[d] - 1, a[i][d] / width[d]);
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
            vector<M>().swap(D);
            for (auto& v : read)
                vector<Pair>().swap(v);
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
                    if (n1 <= 1e-10 * n0)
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
                        A(x, y, -1);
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
            // Drop values at the scale of roundoff from subtractive reconstruction.
            EV dd = H.diagonal().array().sqrt();
            H.prune([&](int i, int j, double x) { return i == j || std::abs(x) > 1e-13 * (dd[i] * dd[j]); });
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
                for (int k = 0; k < 6; k++)
                    if (raw.col(k).norm())
                        raw.col(k).normalize();
                Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(raw);
                qr.setThreshold(1e-6);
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
            chol.compute(h2);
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
            constexpr int per = 2;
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
            EV qq = chol.solve(bb);
            EV q = fa.transpose() * (fa * b) + p2 * qq;
            smooth(r, z);
            for (auto& g : groups) {
                auto t = q.segment(g.off, g.k);
                for (int i : g.nodes)
                    Eigen::Map<V>(z[i].data()).noalias() += nodes[i].w.leftCols(g.k).cast<double>() * t;
            }
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points, const std::vector<Index>& logical_nodes,
        Index extent, const FreeMask& free, const std::function<void(const Field&, Field&, int)>& apply)
        : data(std::make_unique<Data>(points, logical_nodes, extent, free, apply))
    {
    }

    Preconditioner::~Preconditioner() = default;

    void Preconditioner::apply(const Field& r, Field& z) const { data->apply(r, z); }
}
