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
}
