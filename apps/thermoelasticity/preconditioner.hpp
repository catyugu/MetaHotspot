#pragma once
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    inline constexpr std::array<int, 8> corners {0, 2, 6, 8, 18, 20, 24, 26};
    inline constexpr std::array<int, 8> linear_corners {0, 1, 2, 3, 4, 5, 6, 7};
    using FreeMask = std::vector<std::array<bool, 3>>;
    using Emit = std::function<void(int, const std::array<Vec, 3>&)>;
    using Blocks = std::function<void(const Emit&)>;
    using Q1Emit = std::function<void(int, int, const std::array<Vec, 3>&)>;
    using Q1Blocks = std::function<void(const Q1Emit&)>;
    using ElementRow = std::array<std::array<Vec, 3>, 8>;
    using Q1Row = std::function<void(int, int, ElementRow&)>;
    struct FineLevel {
        std::function<void(const std::vector<Vec>&, std::vector<Vec>&)> apply;
        Blocks blocks;
        Q1Row linear_row; // Supplied for the algebraic first transfer (Q1).
    };
    namespace sa {
        struct Hierarchy;
    }
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;
        std::unique_ptr<sa::Hierarchy> aggregation;

    public:
        Preconditioner(const std::vector<Vec>&, const std::vector<int>&, const std::vector<Element>&, const FreeMask&,
            const Q1Blocks&, const FineLevel&, int coarsest_dofs = 5000);
        ~Preconditioner();
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
