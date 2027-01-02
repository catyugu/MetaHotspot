#pragma once
#include "fine_level.hpp"
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    inline constexpr std::array<int, 8> corners {0, 2, 6, 8, 18, 20, 24, 26};
    inline constexpr std::array<int, 8> linear_corners {0, 1, 2, 3, 4, 5, 6, 7};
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
