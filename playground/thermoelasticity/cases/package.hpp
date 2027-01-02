#pragma once
#include "stack.hpp"
namespace examples {
    inline Material substrate()
    {
        return {25,
            [](double t) {
                Matrix c {{{36, 7, 4, 0, 0, 3}, {7, 24, 3, 0, 0, 2}, {4, 3, 12, 0, 0, 0}, {0, 0, 0, 5, 1, 0},
                    {0, 0, 0, 1, 6, 0}, {3, 2, 0, 0, 0, 9}}};
                double x = t / 150;
                double scale = 1e9 * (1 - 17. / 120 * x - 5. / 24 * x * x);
                for (auto& row : c)
                    for (double& v : row)
                        v *= scale;
                return c;
            },
            [](double t) {
                double x = t / 150;
                double a = 1e-6 * (1 + .15 * x + .25 * x * x);
                return Voigt {13 * a, 19 * a, 40 * a, 0, 0, 4 * a};
            }};
    }

    inline Model package(Mesh mesh)
    {
        auto silicon = isotropic(130e9, .28, 2.6e-6);
        auto model = stack(
            {
                {{14, 12, .60}, substrate()},
                {{10, 8, .08}, isotropic(8e9, .32, 28e-6)}, // underfill
                {{8, 6, .35}, silicon},
                {{6, 4, .06}, isotropic(1e9, .38, 45e-6)}, // TIM
                {{12, 10, .50}, isotropic(110e9, .34, 17e-6)}, // copper
            },
            mesh, [](double x, double y, double z) {
                double dx = x - 8, dy = y - 5, dz = z - 1.03;
                return 45 + 65 * std::exp(-(dx * dx + dy * dy) / 9 - dz * dz);
            });
        // Clamp the substrate end and support the bottom without tangential restraint.
        model.prescribed = [](Vec p) { return p[0] == 0 ? Vec {} : Vec {NAN, NAN, p[2] == 0 ? 0. : NAN}; };
        return model;
    }
}
