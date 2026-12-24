#pragma once
#include "../thermo.hpp"
#include <algorithm>
#include <string>

#include <cmath>
#include <stdexcept>

namespace examples {
    using namespace thermo;

    inline Material substrate()
    {
        Matrix c {{{36, 7, 4, 0, 0, 3}, {7, 24, 3, 0, 0, 2}, {4, 3, 12, 0, 0, 0}, {0, 0, 0, 5, 1, 0},
            {0, 0, 0, 1, 6, 0}, {3, 2, 0, 0, 0, 9}}};
        auto sample = [&](double t, double modulus, double expansion) {
            Sample s {t, c, {13, 19, 40, 0, 0, 4}};
            for (auto& row : s.stiffness)
                for (auto& v : row)
                    v *= modulus * 1e9;
            for (auto& v : s.alpha)
                v *= expansion * 1e-6;
            return s;
        };
        return {25, {sample(0, 1, 1), sample(60, .91, 1.1), sample(150, .65, 1.4)}};
    }

    inline Material isotropic(double young, double nu, double alpha)
    {
        double mu = young / (2 * (1 + nu)), lambda = 2 * mu * nu / (1 - 2 * nu);
        Sample s {0, {}, {alpha, alpha, alpha, 0, 0, 0}};
        for (int i = 0; i < 6; ++i) {
            if (i < 3)
                for (int j = 0; j < 3; ++j)
                    s.stiffness[i][j] = lambda;
            s.stiffness[i][i] += i < 3 ? 2 * mu : mu;
        }
        Sample end = s;
        end.temperature = 150;
        return {25, {s, end}};
    }

    inline Model grid(Index count, Vec lengths)
    {
        Model m;
        for (int d = 0; d < 3; ++d)
            for (int i = 0; i <= count[d]; ++i)
                m.axes[d].push_back(lengths[d] * (double(i) / count[d]));
        m.temperature.assign((count[0] + 1) * (count[1] + 1) * (count[2] + 1), 100);
        m.region.assign(count[0] * count[1] * count[2], 0);
        m.materials = {substrate(), isotropic(130e9, .28, 2.6e-6)};
        m.prescribed = [lengths](Vec p) {
            Vec u {NAN, NAN, NAN};
            if (p[2] == 0) {
                if (p[0] == 0 && p[1] == 0)
                    u = {};
                if (p[0] == lengths[0] && p[1] == 0)
                    u[1] = u[2] = 0;
                if (p[0] == 0 && p[1] == lengths[1])
                    u[2] = 0;
            }
            return u;
        };
        return m;
    }

    // n subdivisions per millimetre in plane, one Q2 cell per layer.
    inline Model make_case(const std::string& name, int n)
    {
        if (n < 1 || n > 32)
            throw std::invalid_argument("Expected n in [1,32]");
        if (name == "plate") {
            auto m = grid({8 * n, 6 * n, 2}, {.008, .006, .001});
            m.materials[0] = isotropic(70e9, .33, 23e-6);
            std::fill(m.region.begin() + 48 * n * n, m.region.end(), 1);
            return m;
        }
        if (name != "package")
            throw std::invalid_argument("Expected plate or package");
        const int nx = 14 * n, ny = 12 * n;
        auto m = grid({nx, ny, 5}, {.014, .012, .00159});
        m.axes[2] = {0, .0006, .00068, .00103, .00109, .00159};
        m.materials.push_back(isotropic(8e9, .32, 28e-6)); // underfill
        m.materials.push_back(isotropic(1e9, .38, 45e-6)); // TIM
        m.materials.push_back(isotropic(110e9, .34, 17e-6)); // copper
        constexpr int inset[] = {0, 2, 3, 4, 1};
        constexpr int material[] = {0, 2, 1, 3, 4};
        for (int k = 0; k < 5; ++k) {
            int d = inset[k] * n;
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    m.region[(k * ny + j) * nx + i] = i >= d && i < nx - d && j >= d && j < ny - d ? material[k] : -1;
        }
        size_t a = 0;
        for (double z : m.axes[2])
            for (double y : m.axes[1])
                for (double x : m.axes[0]) {
                    double dx = x - .008, dy = y - .005, dz = z - .00103;
                    m.temperature[a++] = 45 + 65 * std::exp(-(dx * dx + dy * dy) / 9e-6 - dz * dz / 1e-6);
                }
        return m;
    }

    // Uniform rectangular bottom grid, so the two centred coordinates are orthogonal.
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
