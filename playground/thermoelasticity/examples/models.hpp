#pragma once
#include "../thermo.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace examples {
    using namespace thermo;

    inline Material substrate()
    {
        return {25, [](double t) {
            Matrix c {{{36, 7, 4, 0, 0, 3}, {7, 24, 3, 0, 0, 2}, {4, 3, 12, 0, 0, 0},
                {0, 0, 0, 5, 1, 0}, {0, 0, 0, 1, 6, 0}, {3, 2, 0, 0, 0, 9}}};
            double x = t / 150;
            double scale = 1e9 * (1 - 17. / 120 * x - 5. / 24 * x * x);
            for (auto& row : c)
                for (double& v : row)
                    v *= scale;
            return c;
        }, [](double t) {
            double x = t / 150;
            double a = 1e-6 * (1 + .15 * x + .25 * x * x);
            return Voigt {13 * a, 19 * a, 40 * a, 0, 0, 4 * a};
        }};
    }

    inline Material isotropic(double young, double nu, double alpha)
    {
        double mu = young / (2 * (1 + nu)), lambda = 2 * mu * nu / (1 - 2 * nu);
        Matrix c {};
        for (int i = 0; i < 6; ++i) {
            if (i < 3)
                for (int j = 0; j < 3; ++j)
                    c[i][j] = lambda;
            c[i][i] += i < 3 ? 2 * mu : mu;
        }
        return {25, [c](double) { return c; }, [alpha](double) { return Voigt {alpha, alpha, alpha}; }};
    }

    struct Layer {
        Vec size; // mm, centred on the stack
        Material material;
    };

    struct Density {
        double xy, z; // target cells per mm
    };

    inline void subdivide(std::vector<double>& axis, double end, double density)
    {
        double start = axis.back();
        int n = std::max(1, int(std::round((end - start) * density)));
        for (int i = 1; i <= n; ++i)
            axis.push_back(std::lerp(start, end, double(i) / n));
    }

    inline Model stack(const std::vector<Layer>& layers, Density density, double (*temperature)(double, double, double))
    {
        Model m;
        auto& [x, y, z] = m.axes;
        for (int d : {0, 1}) {
            std::vector<double> cuts;
            for (const auto& layer : layers) {
                cuts.push_back(-layer.size[d] / 2);
                cuts.push_back(layer.size[d] / 2);
            }
            std::sort(cuts.begin(), cuts.end());
            auto& axis = m.axes[d];
            axis.push_back(0);
            for (double cut : cuts)
                if (cut - cuts.front() > axis.back())
                    subdivide(axis, cut - cuts.front(), density.xy);
        }

        z.push_back(0);
        for (const auto& [size, material] : layers) {
            int region = int(m.materials.size());
            m.materials.push_back(material);
            auto first = z.size();
            subdivide(z, z.back() + size[2], density.z);
            for (auto k = first; k < z.size(); ++k)
                for (size_t j = 1; j < y.size(); ++j)
                    for (size_t i = 1; i < x.size(); ++i) {
                        bool inside = std::abs(x[i - 1] + x[i] - x.back()) < size[0]
                            && std::abs(y[j - 1] + y[j] - y.back()) < size[1];
                        m.region.push_back(inside ? region : -1);
                    }
        }
        for (double h : z)
            for (double v : y)
                for (double u : x)
                    m.temperature.push_back(temperature(u, v, h));
        for (auto& axis : m.axes)
            for (double& value : axis)
                value *= .001;
        m.prescribed = [](Vec p) { return p[0] == 0 ? Vec {} : Vec {NAN, NAN, NAN}; };
        return m;
    }

    inline Model make_case(const std::string& name, const std::string& level)
    {
        static const std::array<std::string, 4> levels {"coarse", "mid", "fine", "finer"};
        auto i = std::find(levels.begin(), levels.end(), level) - levels.begin();
        if (i == levels.size())
            throw std::invalid_argument("Expected coarse, mid, fine or finer");

        auto silicon = isotropic(130e9, .28, 2.6e-6);
        if (name == "plate") {
            constexpr Density mesh[] {{9.08, 9.08}, {11.7, 11.7}, {15.43, 14.8}, {20.6, 20.6}};
            return stack({
                {{8, 6, .50}, isotropic(70e9, .33, 23e-6)}, // aluminium
                {{8, 6, .50}, silicon},
            }, mesh[i], [](double, double, double) { return 100.; });
        }
        if (name == "package") {
            constexpr Density mesh[] {{5.7, 5.7}, {7.55, 6.9}, {9.3, 9.3}, {12.8, 12.8}};
            return stack({
                {{14, 12, .60}, substrate()},
                {{10, 8, .08}, isotropic(8e9, .32, 28e-6)}, // underfill
                {{8, 6, .35}, silicon},
                {{6, 4, .06}, isotropic(1e9, .38, 45e-6)}, // TIM
                {{12, 10, .50}, isotropic(110e9, .34, 17e-6)}, // copper
            }, mesh[i], [](double x, double y, double z) {
                double dx = x - 8, dy = y - 5, dz = z - 1.03;
                return 45 + 65 * std::exp(-(dx * dx + dy * dy) / 9 - dz * dz);
            });
        }
        throw std::invalid_argument("Expected plate or package");
    }

    // Symmetric rectangular bottom grid, so the two centred coordinates are orthogonal.
    inline double warpage(const Model& m, const Result& r)
    {
        double xx = 0, yy = 0, xw = 0, yw = 0;
        auto bottom = [&](auto visit) {
            for (size_t i = 0; i < r.points.size(); ++i) {
                auto p = r.points[i];
                if (p[2] == 0)
                    visit(p[0] - m.axes[0].back() / 2, p[1] - m.axes[1].back() / 2, r.displacement[i][2]);
            }
        };
        bottom([&](double x, double y, double w) {
            xx += x * x;
            yy += y * y;
            xw += x * w;
            yw += y * w;
        });
        double lo = INFINITY, hi = -INFINITY;
        bottom([&](double x, double y, double w) {
            w -= x * xw / xx + y * yw / yy;
            lo = std::min(lo, w);
            hi = std::max(hi, w);
        });
        return (hi - lo) * 1e6;
    }
} // namespace examples
