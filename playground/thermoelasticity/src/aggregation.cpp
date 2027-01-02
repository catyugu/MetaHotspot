#include "../../../apps/thermoelasticity/smoothed_aggregation.hpp"
#include "multigrid.hpp"

namespace thermo::detail {
    using namespace std;
    using Matrix3 = Eigen::Matrix3d;
    struct BlockRows {
        struct Entry {
            int j;
            Matrix3 a;
        };
        vector<vector<Entry>> rows;
        vector<vector<pair<int, int>>> upper;
        template <class F> void visit(int i, F consume) const
        {
            for (auto& e : rows[i])
                consume(e.j, e.a);
            for (auto [j, k] : upper[i])
                consume(j, Matrix3(rows[j][k].a.transpose()));
        }
        BlockRows(const FreeMask& free, const Q1Blocks& integrate) : rows(free.size())
        {
            // Each color touches disjoint rows. Eliminate constrained columns and rows together.
            auto add = [&](int i, int j, const Matrix3& a) {
                auto& row = rows[i];
                for (auto& e : row)
                    if (e.j == j) {
                        e.a += a;
                        return;
                    }
                row.push_back({j, a});
            };
            integrate([&](int i, int j, const array<Vec, 3>& block) {
                Matrix3 a;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        a(r, c) = free[i][r] && free[j][c] ? block[r][c] : 0.;
                if (i >= j)
                    add(i, j, a);
                else
                    add(j, i, a.transpose());
            });
            upper.resize(rows.size());
            for (int i = 0; i < int(rows.size()); ++i)
                for (int k = 0; k < int(rows[i].size()); ++k)
                    if (int j = rows[i][k].j; j != i)
                        upper[j].push_back({i, k});
        }
        void apply(const vector<Vec>& x, vector<Vec>& y) const
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(rows.size()); ++i) {
                Eigen::Vector3d v = Eigen::Vector3d::Zero();
                visit(i,
                    [&](int j, const auto& a) { v.noalias() += a * Eigen::Map<const Eigen::Vector3d>(x[j].data()); });
                Eigen::Map<Eigen::Vector3d>(y[i].data()) = v;
            }
        }
    };
    struct Aggregation::Impl : sa::Hierarchy {
        size_t nnz = 0, dofs = 0;
        Impl(const vector<Vec>& points, const FreeMask& active, FineLevel fine, int limit, shared_ptr<BlockRows> rows)
            : Hierarchy(points, active, fine, limit, [&](int i, auto consume) { rows->visit(i, consume); })
        {
            auto rank = [&](int i) { return count(active[i].begin(), active[i].end(), true); };
            for (int i = 0; i < int(active.size()); ++i) {
                dofs += rank(i);
                for (auto& e : rows->rows[i])
                    nnz += (i == e.j ? 1 : 2) * rank(i) * rank(e.j);
            }
        }
    };
    Aggregation::Aggregation(const vector<Vec>& points, const FreeMask& active, const Q1Blocks& integrate, int limit)
    {
        auto rows = make_shared<BlockRows>(active, integrate);
        FineLevel fine;
        fine.apply = [rows](auto& x, auto& y) { rows->apply(x, y); };
        fine.blocks = [&](const Emit& emit) {
            for (int i = 0; i < int(points.size()); ++i)
                for (auto& e : rows->rows[i])
                    if (i == e.j) {
                        array<Vec, 3> d;
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                d[r][c] = e.a(r, c);
                        emit(i, d);
                    }
        };
        impl = make_unique<Impl>(points, active, fine, limit, rows);
    }
    void Aggregation::multiply(const vector<Vec>& x, vector<Vec>& y) const { impl->multiply(x, y); }
    Aggregation::~Aggregation() = default;
    void Aggregation::apply(const std::vector<Vec>& x, std::vector<Vec>& y) const { impl->apply(x, y); }

    std::vector<LevelStats> Aggregation::hierarchy() const
    {
        std::vector<LevelStats> stats {{impl->dofs, impl->nnz, 0}};
        // Count active scalar slots in the block graph, excluding rank padding.
        auto count_transfer = [&](const auto& rows, const auto& rank, size_t k) {
            for (size_t i = 0; i < rows.size(); ++i)
                for (auto& e : rows[i]) {
                    int columns
                        = k < impl->levels.size() ? impl->levels[k].h.rank[e.j] : impl->off[e.j + 1] - impl->off[e.j];
                    stats.back().prolongation_nnz += rank(i) * columns;
                }
        };
        count_transfer(
            impl->top.p, [&](size_t i) { return (impl->top.jac->weight(int(i)).diagonal().array() != 0).count(); }, 0);
        for (size_t k = 0; k < impl->levels.size(); ++k) {
            auto& l = impl->levels[k];
            auto& h = l.h;
            LevelStats level {};
            for (size_t i = 0; i < h.A.size(); ++i) {
                level.dofs += h.rank[i];
                for (auto& e : h.A[i])
                    level.operator_nnz += h.rank[i] * h.rank[e.j];
            }
            stats.push_back(level);
            count_transfer(l.t.p, [&](size_t i) { return h.rank[i]; }, k + 1);
        }
        stats.push_back({size_t(impl->off.back()), impl->direct_nnz, 0});
        return stats;
    }
}
