#pragma once
#include <array>
#include <functional>
#include <vector>
namespace thermo::detail {
    using Vector3 = std::array<double, 3>;
    using FreeMask = std::vector<std::array<bool, 3>>;
    using Emit = std::function<void(int, const std::array<Vector3, 3>&)>;
    using Blocks = std::function<void(const Emit&)>;
    using Q1Emit = std::function<void(int, int, const std::array<Vector3, 3>&)>;
    using Q1Blocks = std::function<void(const Q1Emit&)>;
    using ElementRow = std::array<std::array<Vector3, 3>, 8>;
    using Q1Row = std::function<void(int, int, ElementRow&)>;
    struct FineLevel {
        std::function<void(const std::vector<Vector3>&, std::vector<Vector3>&)> apply;
        Blocks blocks;
        Q1Row linear_row; // Supplied for the algebraic first transfer (Q1).
    };
    // Relative positions in the 3 x 3 x 3 vertex star of a Q1 node.
    inline constexpr auto neighbor_slots = [] {
        std::array<std::array<int, 8>, 8> table {};
        for (int a = 0; a < 8; ++a)
            for (int b = 0; b < 8; ++b) {
                int slot = 0, radix = 1;
                for (int d = 0; d < 3; ++d, radix *= 3)
                    slot += radix * (1 + ((b >> d) & 1) - ((a >> d) & 1));
                table[a][b] = slot;
            }
        return table;
    }();
}
