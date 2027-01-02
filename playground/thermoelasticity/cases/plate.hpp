#pragma once
#include "stack.hpp"
namespace examples {
    inline Model plate(Mesh mesh)
    {
        auto silicon = isotropic(130e9, .28, 2.6e-6);
        return stack(
            {
                {{8, 6, .50}, isotropic(70e9, .33, 23e-6)}, // aluminium
                {{8, 6, .50}, silicon},
            },
            mesh, [](double, double, double) { return 100.; });
    }
}
