#pragma once
#include "element.hpp"
#include "multigrid.hpp"
#include <algorithm>
namespace thermo::detail {
    // Each pair belongs to the first incident cell in x-fast traversal.
    template <int P> size_t structural_nnz(const Result<P>& r, const FreeMask& active)
    {
        constexpr int N = node_count<P>;
        // Bits mark the octants occupied by cells already visited at each node.
        std::vector<unsigned char> seen(r.points.size());
        size_t count = 0;
        for (const auto& e : r.elements) {
            for (int a = 0; a < N; ++a) {
                auto i = e.nodes[a];
                auto x = Hex<P>::digit(a);
                int mask = 0;
                for (int d = 0; d < 3; ++d)
                    if (x[d] == P)
                        mask |= 1 << d;
                int rank = std::count(active[i].begin(), active[i].end(), true);
                for (int b = 0; b < N; ++b) {
                    auto y = Hex<P>::digit(b);
                    int shared = 0;
                    for (int d = 0; d < 3; ++d)
                        if (x[d] == y[d] && (x[d] == 0 || x[d] == P))
                            shared |= 1 << d;
                    bool duplicate = false;
                    for (int sub = shared; sub; sub = (sub - 1) & shared)
                        if (seen[i] & (1 << (mask ^ sub))) {
                            duplicate = true;
                            break;
                        }
                    if (!duplicate) {
                        auto& m = active[e.nodes[b]];
                        count += rank * std::count(m.begin(), m.end(), true);
                    }
                }
                seen[i] |= 1 << mask;
            }
        }
        return count;
    }
}
