#pragma once
#include "thermo.hpp"
#include <memory>
namespace thermo::detail {
    using FreeMask = std::vector<std::array<bool, 3>>;
    using Emit = std::function<void(int, int, int, const std::array<Vec, 3>&)>;
    using Blocks = std::function<void(const Emit&)>;
    class Preconditioner {
        struct Data;
        std::unique_ptr<Data> data;

    public:
        Preconditioner(const std::vector<Vec>&, const std::vector<Index>&, Index, const FreeMask&, const Blocks&,
            const std::function<void(const std::vector<Vec>&, std::vector<Vec>&)>&);
        ~Preconditioner();
        void apply(const std::vector<Vec>&, std::vector<Vec>&) const;
    };
}
