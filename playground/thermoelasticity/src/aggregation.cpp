#include "../../../apps/thermoelasticity/smoothed_aggregation.hpp"
#include "multigrid.hpp"

namespace thermo::detail {
    struct Aggregation::Impl : sa::Hierarchy {
        using Hierarchy::Hierarchy;
    };
    Aggregation::Aggregation(const Result<1>& r, const FreeMask& active, const FineLevel& fine, int limit)
        : impl(std::make_unique<Impl>(r.points, r.elements, active, fine, limit))
    {
    }
    Aggregation::~Aggregation() = default;
    void Aggregation::apply(const std::vector<Vec>& x, std::vector<Vec>& y) const { impl->apply(x, y); }

    std::vector<LevelStats> Aggregation::hierarchy() const
    {
        std::vector<LevelStats> stats(1);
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
