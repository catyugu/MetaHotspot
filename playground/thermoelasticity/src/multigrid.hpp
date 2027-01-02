#pragma once
#include "../../../apps/thermoelasticity/fine_level.hpp"
#include "model.hpp"
#include <memory>
namespace thermo::detail {
    inline constexpr std::array<int, 8> corners {0, 2, 6, 8, 18, 20, 24, 26};
    class Aggregation {
        struct Impl;
        std::unique_ptr<Impl> impl;

    public:
        Aggregation(const std::vector<Vec>&, const FreeMask&, const Q1Blocks&, int);
        ~Aggregation();
        void multiply(const std::vector<Vec>&, std::vector<Vec>&) const;
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
        std::vector<LevelStats> hierarchy() const;
    };
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;

    public:
        Preconditioner(const std::vector<Vec>&, const std::vector<int>&, const std::vector<Element<2>>&,
            const FreeMask&, const std::function<void(const std::vector<Vec>&, std::vector<Vec>&)>&, const Blocks&,
            const Q1Blocks&, int coarsest_dofs = 5000);
        ~Preconditioner();
        void multiply(const std::vector<Vec>&, std::vector<Vec>&) const;
        const std::vector<LevelStats>& hierarchy() const;
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
