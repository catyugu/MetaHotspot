#include "preconditioner.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <algorithm>
#include <deque>
#include <exception>
#include <map>
#include <random>
#include <stdexcept>
namespace thermo::detail {
    using namespace std;
    namespace {
        using Sparse = Eigen::SparseMatrix<double>;
        using Triplet = Eigen::Triplet<double>;
        using Vector = Eigen::VectorXd;
        using Dense = Eigen::MatrixXd;
        using Factor = Eigen::SimplicialLDLT<Sparse>;
        using Ids = array<int, 81>;
        struct Mesh {
            vector<int> components;
            vector<Ids> ids;
            vector<Index> cells;
            vector<Dense> stiffness;
            Mesh(const Model& model, const Result& result, const FreeMask& active,
                const function<void(int, double*)>& build)
            {
                vector<int> map(3 * active.size(), -1);
                for (int i = 0; i < int(map.size()); ++i)
                    if (active[i / 3][i % 3]) {
                        map[i] = components.size();
                        components.push_back(i);
                    }
                int nx = model.axes[0].size() - 1, ny = model.axes[1].size() - 1;
                for (int i = 0; i < int(model.region.size()); ++i)
                    if (model.region[i] >= 0)
                        cells.push_back({i % nx, i / nx % ny, i / nx / ny});
                ids.resize(cells.size());
                stiffness.resize(cells.size());
#pragma omp parallel for
                for (int k = 0; k < int(cells.size()); ++k) {
                    for (int j = 0; j < 81; ++j)
                        ids[k][j] = map[3 * result.elements[k].nodes[j / 3] + j % 3];
                    stiffness[k].resize(81, 81);
                    build(k, stiffness[k].data());
                }
            }
            Sparse assemble(const vector<int>& elems, const vector<int>& map, int n) const
            {
                vector<Triplet> t;
                t.reserve(elems.size() * 6561);
                for (int k : elems)
                    for (int j = 0; j < 81; ++j) {
                        int b = ids[k][j];
                        if (b < 0 || map[b] < 0)
                            continue;
                        for (int i = 0; i < 81; ++i) {
                            int a = ids[k][i];
                            if (a >= 0 && map[a] >= 0)
                                t.emplace_back(map[a], map[b], stiffness[k](i, j));
                        }
                    }
                Sparse A(n, n);
                A.setFromTriplets(t.begin(), t.end());
                return A;
            }
        };
        struct Patch {
            vector<int> cells, dofs;
            Factor local;
            Dense modes;

            void setup(const Mesh& mesh, const vector<int>& count, const vector<int>& owners, const vector<int>& visits,
                int seed, vector<int>& map, vector<int>& inside)
            {

                vector<int> all, overlap;
                for (int k : cells) {
                    if (visits[k] > 1)
                        overlap.push_back(k);
                    for (int a : mesh.ids[k])
                        if (a >= 0 && !inside[a]++)
                            all.push_back(a);
                }
                for (int a : all)
                    if (inside[a] == count[a]) {
                        map[a] = dofs.size();
                        dofs.push_back(a);
                    }
                int m = dofs.size();
                if (!m)
                    return;
                // Only functions supported entirely on this patch enter the Dirichlet solve.
                Sparse A = mesh.assemble(cells, map, m);
                local.compute(A);
                if (local.info() != Eigen::Success || local.vectorD().minCoeff() <= 0)
                    throw runtime_error("Singular patch");
                if (overlap.empty())
                    return;
                Vector weight(m);
                for (int i = 0; i < m; ++i)
                    weight[i] = 1. / owners[dofs[i]];
                // GenEO pencil: Neumann energy against partition-weighted overlap energy.
                // The latter vanishes on the artificial boundary, so store just its leading block.
                Sparse B = weight.asDiagonal() * mesh.assemble(overlap, map, m) * weight.asDiagonal();
                int n = m;
                for (int a : all)
                    if (map[a] < 0)
                        map[a] = n++;
                Sparse K = mesh.assemble(cells, map, n);
                Sparse shift(n, n);
                shift.setIdentity();
                K += shift * (K.diagonal().maxCoeff() * 1e-10);
                Factor inverse(K);
                if (inverse.info() != Eigen::Success || inverse.vectorD().minCoeff() <= 0)
                    throw runtime_error("Invalid Neumann factor");
                // Block inverse iteration on the shifted pencil. Normalize in the shifted
                // energy metric, discarding directions annihilated by the overlap operator.
                int p = min(m, 16);
                mt19937 rng(seed);
                normal_distribution<double> normal;
                Dense X = Dense::NullaryExpr(m, p, [&]() { return normal(rng); });
                for (int step = 0; step < 5; ++step) {
                    Dense rhs = Dense::Zero(n, p);
                    rhs.topRows(m) = B * X;
                    Dense Y = inverse.solve(rhs);
                    Dense gram = Y.transpose() * rhs;
                    Eigen::SelfAdjointEigenSolver<Dense> eig(gram);
                    if (eig.info() != Eigen::Success)
                        throw runtime_error("GenEO orthogonalization failed");
                    int keep = (eig.eigenvalues().array() > eig.eigenvalues().maxCoeff() * 1e-13).count();
                    if (!keep)
                        return;
                    X = Y.topRows(m) * eig.eigenvectors().rightCols(keep)
                        * eig.eigenvalues().tail(keep).cwiseSqrt().cwiseInverse().asDiagonal();
                    p = keep;
                }
                Eigen::SelfAdjointEigenSolver<Dense> eig(X.transpose() * (B * X));
                if (eig.info() != Eigen::Success)
                    throw runtime_error("GenEO Ritz projection failed");
                // Ritz values here are reciprocals of the GenEO eigenvalues.
                int keep = min(12, int((eig.eigenvalues().array() > 4.).count()));
                modes = weight.asDiagonal() * X * eig.eigenvectors().rightCols(keep)
                    * eig.eigenvalues().tail(keep).cwiseSqrt().cwiseInverse().asDiagonal();
            }
        };
    } // namespace
    struct Preconditioner::Data {
        vector<int> components;
        deque<Patch> patches;
        Sparse Z;
        Factor coarse;
        explicit Data(const Mesh& mesh) : components(mesh.components)
        {
            int n = components.size();
            vector<int> count(n), owners(n), visits(mesh.cells.size());
            map<Index, int> keys;
            // A common stride in all directions with one shared cell per cut.
            constexpr int stride = 4;
            Index end {};
            for (auto x : mesh.cells)
                for (int j = 0; j < 3; ++j)
                    end[j] = max(end[j], x[j]);
            for (int k = 0; k < int(mesh.cells.size()); ++k) {
                auto x = mesh.cells[k];
                for (int a : mesh.ids[k])
                    if (a >= 0)
                        ++count[a];
                Index lo, hi;
                for (int j = 0; j < 3; ++j) {
                    hi[j] = min(x[j] / stride, max(0, (end[j] - 1) / stride));
                    lo[j] = min(hi[j], (x[j] - 1) / stride);
                }
                for (int i = lo[0]; i <= hi[0]; ++i)
                    for (int j = lo[1]; j <= hi[1]; ++j)
                        for (int l = lo[2]; l <= hi[2]; ++l) {
                            auto [it, added] = keys.emplace(Index {i, j, l}, patches.size());
                            if (added)
                                patches.emplace_back();
                            patches[it->second].cells.push_back(k);
                            ++visits[k];
                        }
            }
            // Count full supports, excluding any patch that cuts a basis function.
            vector<int> seen(n);
            for (auto& patch : patches) {
                for (int k : patch.cells)
                    for (int a : mesh.ids[k])
                        if (a >= 0 && ++seen[a] == count[a])
                            ++owners[a];
                for (int k : patch.cells)
                    for (int a : mesh.ids[k])
                        if (a >= 0)
                            seen[a] = 0;
            }
            exception_ptr error;
#pragma omp parallel
            {
                vector<int> localIndex(n, -1), inside(n);
#pragma omp for schedule(dynamic)
                for (int i = 0; i < int(patches.size()); ++i) {
                    auto& patch = patches[i];
                    try {
                        patch.setup(mesh, count, owners, visits, i, localIndex, inside);
                    }
                    catch (...) {
#pragma omp critical
                        {
                            if (!error)
                                error = current_exception();
                        }
                    }
                    for (int k : patch.cells)
                        for (int a : mesh.ids[k])
                            if (a >= 0) {
                                localIndex[a] = -1;
                                inside[a] = 0;
                            }
                }
            }
            if (error)
                rethrow_exception(error);
            vector<Triplet> t;
            int nc = 0;
            for (auto& patch : patches) {
                for (int j = 0; j < patch.modes.cols(); ++j) {
                    for (int i = 0; i < int(patch.dofs.size()); ++i)
                        t.emplace_back(patch.dofs[i], nc, patch.modes(i, j));
                    ++nc;
                }
                patch.modes.resize(0, 0);
            }
            Z.resize(n, nc);
            Z.setFromTriplets(t.begin(), t.end());
            if (!nc)
                return;
            t.clear();
            // Accumulate the lower triangle of Z^T K Z element by element.
            Eigen::SparseMatrix<double, Eigen::RowMajor> rows = Z;
            map<pair<int, int>, double> entries;
            for (int k = 0; k < int(mesh.cells.size()); ++k) {
                vector<int> cols;
                for (int a : mesh.ids[k])
                    if (a >= 0)
                        for (decltype(rows)::InnerIterator it(rows, a); it; ++it)
                            cols.push_back(it.col());
                sort(cols.begin(), cols.end());
                cols.erase(unique(cols.begin(), cols.end()), cols.end());
                Dense P = Dense::Zero(81, cols.size());
                for (int i = 0; i < 81; ++i)
                    if (int a = mesh.ids[k][i]; a >= 0)
                        for (decltype(rows)::InnerIterator it(rows, a); it; ++it)
                            P(i, lower_bound(cols.begin(), cols.end(), it.col()) - cols.begin()) = it.value();
                Dense C = P.transpose() * (mesh.stiffness[k] * P);
                for (int j = 0; j < C.cols(); ++j)
                    for (int i = j; i < C.rows(); ++i)
                        entries[{cols[i], cols[j]}] += C(i, j);
            }
            for (auto [ij, v] : entries)
                t.emplace_back(ij.first, ij.second, v);
            Sparse C(nc, nc);
            C.setFromTriplets(t.begin(), t.end());
            coarse.compute(C);
            if (coarse.info() != Eigen::Success || coarse.vectorD().minCoeff() <= 0)
                throw runtime_error("Singular coarse problem");
        }
        Vector solve(const Vector& b) const
        {
            Vector x = Vector::Zero(b.size());
            if (Z.cols())
                x = Z * coarse.solve(Z.transpose() * b);
            vector<Vector> corrections(patches.size());
#pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < int(patches.size()); ++i) {
                auto& p = patches[i];
                if (!p.dofs.empty())
                    corrections[i] = p.local.solve(b(p.dofs));
            }
            for (int i = 0; i < int(patches.size()); ++i)
                if (!patches[i].dofs.empty())
                    x(patches[i].dofs) += corrections[i];
            return x;
        }
    };

    Preconditioner::Preconditioner(
        const Model& m, const Result& r, const FreeMask& d, const function<void(int, double*)>& build)
    {
        Mesh mesh(m, r, d, build);
        data = make_unique<Data>(mesh);
    }
    Preconditioner::~Preconditioner() = default;
    void Preconditioner::apply(const vector<Vec>& r, vector<Vec>& z) const
    {
        Vector b(data->components.size());
        int i = 0;
        for (int k : data->components)
            b[i++] = r[k / 3][k % 3];
        Vector x = data->solve(b);
        i = 0;
        for (int k : data->components)
            z[k / 3][k % 3] = x[i++];
    }
}
