#include "preconditioner.hpp"
#include <iostream>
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
    using Field=std::vector<Vec>;
    struct Preconditioner::Data {
        using V=Eigen::Vector3d;
        using M=Eigen::Matrix3d;
        using F=Eigen::Matrix3f;
        using EV=Eigen::VectorXd;
        using S=Eigen::SparseMatrix<double>;
        using Mul=std::function<void(const Field&,Field&,int)>;
        struct Pair{int row, hi, dim;};
        static constexpr int modes=6;
        struct Edge { int lo=-1; F L=F::Zero(); };
        struct Group { Index cell; int off,k; };
        struct Vertex { Index cell; int fine; std::array<int,3> dof; };
        struct Stencil { std::array<int,8> vertices; int count=0; };
        struct Level {
            S A,P; // A is one scalar lower triangle, including lower diagonal blocks.
            std::vector<Group> blocks;
            std::vector<M> D;
            double omega=1;
            struct Entry{M a; int row;};
            std::vector<Entry> lower;
            std::vector<int> ptr;
        };
        std::vector<F> inv;
        std::vector<Edge> factor;
        std::vector<std::array<int,3>> child;
        mutable Field work;
        std::vector<Vertex> vertices;
        std::vector<Stencil> stencils;
        std::vector<int> layout;
        Index fine;
        int nc=0;
        std::vector<Level> levels;
        Eigen::SimplicialLDLT<S> chol;
        static int off(Index a,Index n){return a[0]+n[0]*(a[1]+n[1]*a[2]);}
        static bool inside(Index a,Index n){for(int d=0;d<3;++d)if(a[d]<0||a[d]>=n[d])return false;return true;}
        static void prepare(Level& h) {
            h.omega=getenv("SOR")?atof(getenv("SOR")):1.;
            if(!(h.omega>0 && h.omega<2))throw std::invalid_argument("invalid omega");
            std::vector<int> end(h.A.rows());
            for(auto& g:h.blocks) {
                M block=M::Identity();
                block.topLeftCorner(g.k,g.k)=h.A.block(g.off,g.off,g.k,g.k);
                M d=block.selfadjointView<Eigen::Lower>();
                Eigen::LLT<M> ll(d);
                if(ll.info()!=Eigen::Success) throw std::runtime_error("nonpositive coarse block");
                h.D.push_back(h.omega*ll.solve(M::Identity()));
                for(int i=g.off;i<g.off+g.k;++i)end[i]=g.off+g.k;
            }
            std::vector<int> owner(end.size()), pos(h.blocks.size(),-1);
            for(int i=0;i<int(h.blocks.size());++i){
                auto g=h.blocks[i];
                for(int j=0;j<g.k;++j)owner[g.off+j]=i;
            }
            h.lower.reserve(h.A.nonZeros()/9);
            for(auto g:h.blocks){
                int start=h.lower.size();
                h.ptr.push_back(start);
                for(int j=0;j<g.k;++j)
                    for(S::InnerIterator a(h.A,g.off+j);a;++a)if(a.row()>=g.off+g.k){
                        int t=owner[a.row()];
                        if(pos[t]<start){
                            pos[t]=h.lower.size();
                            h.lower.push_back({M::Zero(),t});
                        }
                        h.lower[pos[t]].a(a.row()-h.blocks[t].off,j)=a.value();
                    }
            }
            h.ptr.push_back(h.lower.size());
            S().swap(h.A);
        }
        EV cycle(int l,const EV& b) const {
            if(l==int(levels.size()))return chol.solve(b);
            const auto& h=levels[l];
            const int n=h.blocks.size();
            std::vector<V> y(n,V::Zero()),r(n),c(n,V::Zero());
            double d=1-h.omega;
            for(int i=0;i<n;++i){
                auto g=h.blocks[i];
                for(int j=0;j<g.k;++j)y[i][j]+=b[g.off+j];
                r[i]=d*y[i];
                y[i]=(h.D[i]*y[i]).eval();
                for(int k=h.ptr[i];k<h.ptr[i+1];++k){
                    auto& e=h.lower[k];y[e.row].noalias()-=e.a*y[i];
                }
            }
            EV v(b.size());
            for(int i=0;i<n;++i){
                for(int k=h.ptr[i];k<h.ptr[i+1];++k){
                    auto& e=h.lower[k];r[i].noalias()-=e.a.transpose()*y[e.row];
                }
                auto g=h.blocks[i];for(int j=0;j<g.k;++j)v[g.off+j]=r[i][j];
            }
            v=h.P*cycle(l+1,h.P.transpose()*v);
            for(int i=0;i<n;++i){
                auto g=h.blocks[i];for(int j=0;j<g.k;++j)c[i][j]=v[g.off+j];
                for(int k=h.ptr[i];k<h.ptr[i+1];++k){
                    auto& e=h.lower[k];r[e.row].noalias()-=e.a*c[i];
                }
            }
            for(int i=n-1;i>=0;--i){
                for(int k=h.ptr[i];k<h.ptr[i+1];++k){
                    auto& e=h.lower[k];r[i].noalias()-=e.a.transpose()*r[e.row];
                }
                r[i]=(d*c[i]+h.D[i]*r[i]).eval();
                auto g=h.blocks[i];for(int j=0;j<g.k;++j)v[g.off+j]=y[i][j]+r[i][j];
            }
            return v;
        }
        EV restrict(const Field& r) const {
            EV q=EV::Zero(nc);
            #pragma omp parallel for schedule(static)
            for(int v=0;v<int(vertices.size());++v) {
                const auto& p=vertices[v]; V b=V::Zero();
                Index a{2*p.cell[0],2*p.cell[1],2*p.cell[2]};
                for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
                    Index n{a[0]+x,a[1]+y,a[2]+z}; if(!inside(n,fine))continue;
                    int i=layout[off(n,fine)];if(i<0)continue;
                    double w=std::ldexp(1.,-(abs(x)+abs(y)+abs(z)));
                    b.noalias()+=w*Eigen::Map<const V>(r[i].data());
                }
                for(int c=0;c<3;++c)if(p.dof[c]>=0)q[p.dof[c]]=b[c];
            }
            return q;
        }
        V prolong_node(int i,const EV& x) const {
            V y=V::Zero(); const auto& s=stencils[i];
            for(int k=0;k<s.count;++k){
                const auto& p=vertices[s.vertices[k]];for(int j=0;j<3;++j)if(p.dof[j]>=0)y[j]+=x[p.dof[j]];
            }
            return y/s.count;
        }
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
        Data(const std::vector<Vec>& p,const std::vector<Index>& a,Index nn,const FreeMask& free,
            const Mul& A,const Q1Blocks& quadrature,int coarsest_dofs):fine(nn)
        {
            using namespace std;
            const int n=p.size();
            if(coarsest_dofs<1)throw invalid_argument("coarsest_dofs must be positive");
            layout.assign(nn[0]*nn[1]*nn[2],-1);
            for(int i=0;i<n;++i)layout[off(a[i],nn)]=i;
            work.resize(n);factor.resize(n);inv.resize(n);
            {
                vector<int> order;for(int i:layout)if(i>=0)order.push_back(i);
                vector<array<Edge,3>> e(n);vector<M> D(n,M::Zero());
            array<vector<int>,27> col; array<vector<Pair>,27> read;
            auto color=[](Index a){return a[0]%3+3*(a[1]%3+3*(a[2]%3));};
            for (int i = 0; i < n; ++i) {

                col[color(a[i])].push_back(i);
            }

            for (int i = 0; i < n; i++)
                for (int d = 0; d < 3; ++d)
                    if (a[i][d] % 2)
                        for (int t : {-1, 1}) {
                            auto b = a[i];
                            b[d] += t;
                            if (!inside(b, nn))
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
            }
            Index coarse{(nn[0]+1)/2,(nn[1]+1)/2,(nn[2]+1)/2};
            vector<int> low(coarse[0]*coarse[1]*coarse[2],-1);
            for(int i:layout)if(i>=0 && ((a[i][0]|a[i][1]|a[i][2])&1)==0){
                Index g{a[i][0]/2,a[i][1]/2,a[i][2]/2};
                low[off(g,coarse)]=vertices.size();
                vertices.push_back({g,i,{0,0,0}});
            }
            stencils.resize(n);
            for(int i=0;i<n;++i) {
                auto& s=stencils[i];Index g{a[i][0]/2,a[i][1]/2,a[i][2]/2};
                for(int z=0;z<=(a[i][2]&1);++z)for(int y=0;y<=(a[i][1]&1);++y)for(int x=0;x<=(a[i][0]&1);++x) {
                    Index j{g[0]+x,g[1]+y,g[2]+z};
                    if(!inside(j,coarse)||low[off(j,coarse)]<0)throw runtime_error("Q1 vertex missing");
                    int v=low[off(j,coarse)];s.vertices[s.count++]=v;
                    for(int c=0;c<3;++c)if(!free[i][c])vertices[v].dof[c]=-1;
                }
            }
            vector<Group> ag;
            vector<int> vertex_at_fine(n,-1);
            for(int v=0;v<int(vertices.size());++v){
                auto& g=vertices[v];int start=nc;
                vertex_at_fine[g.fine]=v;
                for(int& j:g.dof)if(j>=0)j=nc++;
                int k=nc-start;if(!k)continue;
                ag.push_back({g.cell,start,k});
            }
            if(nc==0)throw runtime_error("Q1 coarse space empty with current constraints");
            std::cerr<<"Q1 vertices "<<vertices.size()<<" free DOFs "<<nc<<"\n";
            size_t nnz=0;
            auto columns=[&](auto fn){
                for(const auto& v:vertices) {
                    vector<int> ids; const auto& g=v.cell;
                    for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x) {
                        Index a{g[0]+x,g[1]+y,g[2]+z};if(!inside(a,coarse))continue;
                        int j=low[off(a,coarse)];if(j<0)continue;
                        for(int d:vertices[j].dof)if(d>=0)ids.push_back(d);
                    }
                    // Lexicographic logical lattice walk above is precisely global dof order.
                    for(int c:v.dof)if(c>=0)fn(c,lower_bound(ids.begin(),ids.end(),c),ids.end());
                }
            };
            columns([&](int c,auto begin,auto end){nnz+=end-begin;});
            S H(nc,nc); H.reserve(nnz);
            columns([&](int c,auto begin,auto end){H.startVec(c); for(auto j=begin;j!=end;++j)H.insertBack(*j,c)=0.;}); H.finalize();
            quadrature([&](int i,int j,const array<Vec,3>& b){
                const auto& u=vertices[vertex_at_fine[i]].dof;const auto& v=vertices[vertex_at_fine[j]].dof;
                for(int r=0;r<3;++r)if(u[r]>=0)for(int c=0;c<3;++c)if(v[c]>=0){
                    if(i==j && r<c)continue;
                    int row=max(u[r],v[c]),col=min(u[r],v[c]);
                    auto beg=H.innerIndexPtr()+H.outerIndexPtr()[col],end=H.innerIndexPtr()+H.outerIndexPtr()[col+1];
                    auto k=lower_bound(beg,end,row);
                    if(k==end||*k!=row)std::abort();
                    H.valuePtr()[k-H.innerIndexPtr()]+=b[r][c];
                }
            });
            H.prune([](int,int,double v){return v!=0.;});H.makeCompressed();H.data().squeeze();
            vector<int>().swap(vertex_at_fine);
            if(std::getenv("Q1_VERIFY")) {
                Field u(n),r(n);
                for(int seed=1;seed<=3;++seed){
                    EV x(nc);for(int i=0;i<nc;++i)x[i]=sin(i*0.731+seed)+cos(i*1.127-seed);
                    for(int i=0;i<n;++i)Eigen::Map<V>(u[i].data())=prolong_node(i,x);
                    for(int i=0;i<n;++i)for(int c=0;c<3;++c)if(!free[i][c]&&u[i][c]!=0)throw runtime_error("Q1 constraint failure");
                    A(u,r,-1); EV want=restrict(r),got=H.selfadjointView<Eigen::Lower>()*x;
                    double diff=(want-got).norm()/want.norm();
                    std::cerr<<"Q1 Galerkin relative check "<<diff<<"\n";
                    if(diff>1e-11)throw runtime_error("Q1 Galerkin mismatch");
                }
            }
            // Protect knot planes of exposed original cell faces and essential constraints.
            // Hence all nested cells lie inside the occupied domain before interpolating.
            std::array<std::vector<char>,3> fixed; std::array<std::vector<int>,3> knots;
            std::array<std::vector<double>,3> coord;
            for(int d=0;d<3;++d){fixed[d].resize(coarse[d]);coord[d].resize(coarse[d]);for(int i=0;i<coarse[d];++i)knots[d].push_back(i);}
            for(const auto& v:vertices)for(int d=0;d<3;++d){
                coord[d][v.cell[d]]=p[v.fine][d];
                if(*min_element(v.dof.begin(),v.dof.end())<0)fixed[d][v.cell[d]]=true;
            }
            for(int i=0;i<n;++i)if((a[i][0]&a[i][1]&a[i][2]&1)){
                for(int d=0;d<3;++d)for(int sign:{-1,1}){
                    Index j=a[i];j[d]+=2*sign;
                    if(!inside(j,nn)||layout[off(j,nn)]<0)fixed[d][(a[i][d]+sign)/2]=true;
                }
            }
            for(int d=0;d<3;++d){fixed[d].front()=true;fixed[d].back()=true;}
            std::vector<std::array<int,3>> prev(vertices.size());
            for(int i=0;i<int(vertices.size());++i)prev[i]=vertices[i].dof;
            for(;;){
                std::cerr<<"level "<<H.rows()<<" lower nnz "<<H.nonZeros()<<"\n";
                if(H.rows()<=coarsest_dofs)break;
                auto& h=levels.emplace_back();h.A.swap(H);h.blocks.swap(ag);
                std::array<std::vector<int>,3> next;
                for(int d=0;d<3;++d){
                    const auto& k=knots[d];next[d].push_back(k.front());
                    for(int lo=0,hi=1;hi<int(k.size());++hi)if(fixed[d][k[hi]]){
                        for(int j=lo+2;j<hi;j+=2)next[d].push_back(k[j]);
                        next[d].push_back(k[hi]);lo=hi;
                    }
                }
                std::vector<std::array<int,3>> ids(vertices.size(),{-1,-1,-1});
                int count=0;
                for(auto& g:h.blocks){ Index j=g.cell;
                    bool keep=true;for(int d=0;d<3;++d)keep&=binary_search(next[d].begin(),next[d].end(),j[d]);
                    if(!keep)continue;
                    int v=low[off(j,coarse)],start=count;
                    for(int c=0;c<3;++c)if(prev[v][c]>=0)ids[v][c]=count++;
                    ag.push_back({j,start,count-start});
                }
                if(count>=h.A.rows())throw runtime_error("protected geometry cannot coarsen to requested threshold");
                std::vector<Eigen::Triplet<double>> ts;ts.reserve(h.A.rows()*3);
                for(auto& g:h.blocks){int v=low[off(g.cell,coarse)];int k[3][2],nt[3];double w[3][2];
                    for(int d=0;d<3;++d){int j=g.cell[d];auto hi=lower_bound(next[d].begin(),next[d].end(),j);
                        if(*hi==j){nt[d]=1;k[d][0]=j;w[d][0]=1;}
                        else{nt[d]=2;k[d][0]=*(hi-1);k[d][1]=*hi;
                            w[d][1]=(coord[d][j]-coord[d][k[d][0]])/(coord[d][k[d][1]]-coord[d][k[d][0]]);w[d][0]=1.-w[d][1];}
                    }
                    for(int z=0;z<nt[2];++z)for(int y=0;y<nt[1];++y)for(int x=0;x<nt[0];++x){
                        int u=low[off({k[0][x],k[1][y],k[2][z]},coarse)];
                        if(u<0)throw runtime_error("nested Q1 support outside active mesh");
                        for(int c=0;c<3;++c)if(prev[v][c]>=0&&ids[u][c]>=0)
                            ts.emplace_back(prev[v][c],ids[u][c],w[0][x]*w[1][y]*w[2][z]);
                    }
                }
                h.P.resize(h.A.rows(),count);h.P.setFromTriplets(ts.begin(),ts.end());decltype(ts)().swap(ts);prev.swap(ids);knots.swap(next);
                S tmp=h.A.selfadjointView<Eigen::Lower>()*h.P;
                H=h.P.transpose()*tmp;H.prune([](int r,int c,double v){return r>=c && v!=0.;});H.makeCompressed();H.data().squeeze();prepare(h);
            }
            chol.compute(H);
            if(chol.info()!=Eigen::Success||(chol.vectorD().array()<=0).any())throw runtime_error("coarsest not SPD");
        }
        void apply(const Field& r,Field& z) const{
            EV q=cycle(0,restrict(r));auto& y=work;smooth(r,y);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<int(r.size());++i){
                V v=Eigen::Map<const V>(y[i].data());
                for(int k:child[i]){if(k<0)break;v.noalias()-=factor[k].L.cast<double>().transpose()*Eigen::Map<const V>(y[k].data());}
                v.noalias()+=prolong_node(i,q);Eigen::Map<V>(z[i].data())=v;
            }
        }
    };
    Preconditioner::Preconditioner(const std::vector<Vec>& points,const std::vector<Index>& logical_nodes,
        Index extent,const FreeMask& free,const std::function<void(const Field&,Field&,int)>& apply,const Q1Blocks& quadrature,int coarsest_dofs)
        : data(std::make_unique<Data>(points,logical_nodes,extent,free,apply,quadrature,coarsest_dofs)) {}
    Preconditioner::~Preconditioner()=default;
    void Preconditioner::apply(const Field& r,Field& z)const{data->apply(r,z);}
}
