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
        // Eliminate consecutive columns sharing the same remaining neighbours.
        struct Front {
            int start;
            vector<int> rows;
            Dense L, W;
        };
        struct BlockFactor {
            Eigen::PermutationMatrix<Eigen::Dynamic> perm;
            vector<Front> fronts;
            Vector apply(const Vector& b) const {
                Vector x=perm.transpose()*b;
                Vector tmp(b.size());
                for(auto& f:fronts){
                    auto t=x.segment(f.start,f.L.rows());
                    f.L.triangularView<Eigen::Lower>().solveInPlace(t);
                    auto y=tmp.head(f.rows.size());
                    y.noalias()=f.W*t;
                    for(int i=0;i<y.size();++i)x[f.rows[i]]-=y[i];
                }
                for(auto it=fronts.rbegin();it!=fronts.rend();++it){
                    auto& f=*it;
                    auto t=x.segment(f.start,f.L.rows());
                    auto y=tmp.head(f.rows.size());
                    for(int i=0;i<y.size();++i)y[i]=x[f.rows[i]];
                    t.noalias()-=f.W.transpose()*y;
                    f.L.transpose().triangularView<Eigen::Upper>().solveInPlace(t);
                }
                return perm*x;
            }
            void compute(const Sparse& A) {
                Eigen::AMDOrdering<int> order;
                order(A.selfadjointView<Eigen::Lower>(),perm);
                int n=A.rows();
                Dense M=Dense::Zero(n,n);
                Eigen::PermutationMatrix<Eigen::Dynamic> ip=perm.inverse();
                vector<vector<int>> graph(n);
                for(int j=0;j<n;++j)
                    for(Sparse::InnerIterator it(A,j);it;++it){
                        int a=ip.indices()[it.row()], b=ip.indices()[j];
                        if(a<b) swap(a,b);
                        M(a,b)=it.value();
                        if(a>b)graph[b].push_back(a);
                    }
                for(int j=0;j<n;){
                    auto& r=graph[j];
                    sort(r.begin(),r.end());
                    r.erase(unique(r.begin(),r.end()),r.end());
                    int w=1;
                    while(w<=int(r.size()) && r[w-1]==j+w){
                        auto& next=graph[j+w];
                        if(!all_of(next.begin(),next.end(),[&](int i){return binary_search(r.begin()+w,r.end(),i);})) break;
                        ++w;
                    }
                    r.erase(r.begin(),r.begin()+w-1);
                    if(!r.empty()){
                        auto& next=graph[r.front()];
                        next.insert(next.end(),r.begin()+1,r.end());
                    }
                    Eigen::LLT<Dense> chol(M.block(j,j,w,w));
                    if(chol.info()!=Eigen::Success)throw runtime_error("Nonpositive local pivot");
                    int h=r.size();
                    Dense W(h,w);
                    for(int a=0;a<h;++a)W.row(a)=M.block(r[a],j,1,w);
                    Dense L=chol.matrixL();
                    if(h){
                        auto wt=W.transpose(); L.triangularView<Eigen::Lower>().solveInPlace(wt);
                        Dense update=W*W.transpose();
                        for(int b=0;b<h;++b)
                            for(int a=b;a<h;++a)M(r[a],r[b])-=update(a,b);
                    }
                    fronts.push_back({j,move(r),move(L),move(W)});
                    j+=w;
                }
            }
            Dense solve(const Dense& b) const {
                Dense x=perm.transpose()*b;
                for(auto& f:fronts){
                    auto t=x.middleRows(f.start,f.L.rows());
                    f.L.triangularView<Eigen::Lower>().solveInPlace(t);
                    if(f.rows.size()) x(f.rows,Eigen::all)-=(f.W*t).eval();
                }
                for(auto it=fronts.rbegin();it!=fronts.rend();++it){
                    auto& f=*it;
                    auto t=x.middleRows(f.start,f.L.rows());
                    if(f.rows.size())t.noalias()-=f.W.transpose()*x(f.rows,Eigen::all).eval();
                    f.L.transpose().triangularView<Eigen::Upper>().solveInPlace(t);
                }
                return perm*x;
            }
        };
        struct Mesh {
            vector<int> components;
            vector<Ids> ids;
            vector<Index> cells;
            vector<array<double,3321>> stiffness;
            double entry(int k, int i, int j) const {
                if (i < j) swap(i,j);
                return stiffness[k][i*(i+1)/2+j];
            }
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
                    Dense K(81,81);
                    build(k,K.data());
                    for(int i=0;i<81;++i)
                        for(int j=0;j<=i;++j)
                            stiffness[k][i*(i+1)/2+j]=K(i,j);
                }
            }
            Sparse assemble(const vector<int>& elems, const vector<int>& map, int n, bool triangular=false) const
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
                            if (a >= 0 && map[a] >= (triangular ? map[b] : 0))
                                t.emplace_back(map[a], map[b], entry(k,i,j));
                        }
                    }
                Sparse A(n, n);
                A.setFromTriplets(t.begin(), t.end());
                return A;
            }
        };
        struct Patch {
            vector<int> cells, dofs;
            BlockFactor local;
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
                Sparse A = mesh.assemble(cells, map, m, true);
                local.compute(A);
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
                Sparse K = mesh.assemble(cells, map, n, true);
                Sparse shift(n, n);
                shift.setIdentity();
                K += shift * (K.diagonal().maxCoeff() * 1e-10);
                BlockFactor inverse;
                inverse.compute(K);
                // Block inverse iteration on the shifted pencil. Normalize in the shifted
                // energy metric, discarding directions annihilated by the overlap operator.
                int p = min(m, 10);
                mt19937 rng(seed);
                normal_distribution<double> normal;
                Dense X = Dense::NullaryExpr(m, p, [&]() { return normal(rng); });
                for (int step = 0; step < 2; ++step) {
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
                int keep = min(8, int((eig.eigenvalues().array() > 4.).count()));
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
            constexpr int stride = 3;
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
                Dense K(81,81);
                for(int i=0;i<81;++i)
                    for(int j=0;j<=i;++j)
                        K(i,j)=K(j,i)=mesh.entry(k,i,j);
                Dense C = P.transpose() * (K * P);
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
                    corrections[i] = p.local.apply(b(p.dofs));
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

