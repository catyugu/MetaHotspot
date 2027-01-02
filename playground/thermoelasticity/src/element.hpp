#pragma once
#include "model.hpp"
#include <cmath>
namespace thermo {
    template <int P> struct Hex {
        static_assert(P == 1 || P == 2);
        static constexpr int width = P + 1, N = node_count<P>;
        using Local = std::array<Vec, N>;
        static Index digit(int k) { return {k % width, k / width % width, k / (width * width)}; }

        struct Basis {
            Local gradient;
            double weight;
            Vec position;
        };

        // Reference cell [0,1]^3. The same basis serves integration and stress recovery.
        static std::array<Basis, N> basis(bool gauss)
        {
            double h = gauss ? std::sqrt(0.15) : 0.5;
            Vec x {0.5 - h, 0.5, 0.5 + h}, w {5. / 18, 4. / 9, 5. / 18};
            if constexpr (P == 1) {
                h = gauss ? std::sqrt(1. / 12) : .5;
                x = {.5 - h, .5 + h};
                w = {.5, .5};
            }
            std::array<Basis, N> result;
            for (int q = 0; q < N; ++q) {
                auto [i, j, k] = digit(q);
                result[q].position = {x[i], x[j], x[k]};
                result[q].weight = w[i] * w[j] * w[k];
                for (int a = 0; a < N; ++a) {
                    Vec f, d;
                    for (int r = 0; r < 3; ++r) {
                        double s = x[digit(q)[r]];
                        int m = digit(a)[r];
                        if constexpr (P == 1) {
                            f[r] = m ? s : 1 - s;
                            d[r] = m ? 1 : -1;
                        }
                        else {
                            f[r] = Vec {(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)}[m];
                            d[r] = Vec {4 * s - 3, 4 - 8 * s, 4 * s - 1}[m];
                        }
                    }
                    result[q].gradient[a] = {d[0] * f[1] * f[2], f[0] * d[1] * f[2], f[0] * f[1] * d[2]};
                }
            }
            return result;
        }
    };
}
