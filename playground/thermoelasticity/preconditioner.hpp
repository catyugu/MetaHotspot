#pragma once
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    inline constexpr std::array<int, 8> corners {0, 2, 6, 8, 18, 20, 24, 26};
    using FreeMask = std::vector<std::array<bool, 3>>;
    using Emit = std::function<void(int, int, int, const std::array<Vec, 3>&)>;
    using Blocks = std::function<void(const Emit&)>;
    using Q1Emit = std::function<void(int,int,const std::array<Vec,3>&)>;
    using Q1Blocks = std::function<void(const Q1Emit&)>;
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;

    public:
        Preconditioner(const std::vector<Vec>&, const std::vector<int>&, const std::vector<Element>&, const FreeMask&, const std::function<void(const std::vector<Vec>&, std::vector<Vec>&)>&,
            const Blocks&, const Q1Blocks&, int coarsest_dofs = 5000);
        ~Preconditioner();
        const std::vector<LevelStats>& hierarchy() const;
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
