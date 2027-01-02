#pragma once
#include "../src/model.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace examples {
    using namespace thermo;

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

    struct Mesh {
        Vec density; // cells/mm
        Index counts {}; // optional exact totals before refinement
        int refine = 1;
    };

    inline std::vector<double> partition(const std::vector<double>& cuts, const Mesh& mesh, int d)
    {
        const int segments = int(cuts.size()) - 1;
        int total = mesh.counts[d];
        if (total && total < segments)
            throw std::invalid_argument("Too few cells for layer boundaries");
        std::vector<double> axis {0};
        int used = 0;
        for (int i = 1; i <= segments; ++i) {
            double length = cuts[i] - cuts[i - 1];
            double target
                = total ? total * (cuts[i] - cuts.front()) / (cuts.back() - cuts.front()) : length * mesh.density[d];
            if (target > 1e6)
                throw std::invalid_argument("Excessive grid dimension");
            int n = total ? std::clamp(int(std::round(target)) - used, 1, total - used - (segments - i))
                          : std::max(1, int(std::round(target)));
            used += n;
            if (used > 1000000 / mesh.refine)
                throw std::invalid_argument("Excessive grid dimension");
            n *= mesh.refine;
            for (int j = 1; j <= n; ++j)
                axis.push_back(std::lerp(cuts[i - 1] - cuts.front(), cuts[i] - cuts.front(), double(j) / n));
        }
        return axis;
    }

    inline Model stack(const std::vector<Layer>& layers, Mesh mesh, double (*temperature)(double, double, double))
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
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            m.axes[d] = partition(cuts, mesh, d);
        }
        std::vector<double> heights {0};
        for (const auto& layer : layers)
            heights.push_back(heights.back() + layer.size[2]);
        z = partition(heights, mesh, 2);
        if (double(x.size()) * y.size() * z.size() > 8e7)
            throw std::invalid_argument("Grid too large");
        size_t first = 1;
        for (const auto& [size, material] : layers) {
            int region = int(m.materials.size());
            m.materials.push_back(material);
            size_t end = 1 + (std::lower_bound(z.begin(), z.end(), heights[region + 1]) - z.begin());
            for (auto k = first; k < end; ++k)
                for (size_t j = 1; j < y.size(); ++j)
                    for (size_t i = 1; i < x.size(); ++i) {
                        bool inside = std::abs(x[i - 1] + x[i] - x.back()) < size[0]
                            && std::abs(y[j - 1] + y[j] - y.back()) < size[1];
                        m.region.push_back(inside ? region : -1);
                    }
            first = end;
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

}
