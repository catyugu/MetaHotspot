#pragma once
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    using FreeMask = std::vector<std::array<bool, 3>>;
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;

    public:
        Preconditioner(const std::vector<Vec>&, const std::vector<Index>&, Index, const FreeMask&,
            const std::function<void(const std::vector<Vec>&, std::vector<Vec>&, int)>&);
        ~Preconditioner();
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
