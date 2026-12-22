#pragma once
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    using FreeMask = std::vector<std::array<bool, 3>>;
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;

    public:
        Preconditioner(const Model&, const Result&, const FreeMask&, const std::function<void(int, double*)>&);
        ~Preconditioner();
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
