#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace thermo {
    using Vec = std::array<double, 3>;
    using Voigt = std::array<double, 6>; // xx yy zz yz xz xy, engineering shear strains
    using Matrix = std::array<Voigt, 6>;
    using Index = std::array<int, 3>;

    struct Material {
        double reference;
        std::function<Matrix(double)> stiffness;
        std::function<Voigt(double)> alpha; // instantaneous
        Voigt thermal_strain(double t) const;
    };

    struct Model {
        std::array<std::vector<double>, 3> axes;
        std::vector<double> temperature; // vertices, x fastest
        std::vector<int> region; // cells, x fastest, -1 for void
        std::vector<Material> materials;
        std::function<Vec(Vec)> prescribed; // NaN for free components
        std::vector<Vec> vertices; // Optional physical Q1 vertices in the same order as temperature.
    };

    struct Element {
        std::array<int, 27> nodes; // x fastest
        int region;
    };

    inline constexpr double default_tolerance = 1e-3;

    struct LevelStats {
        std::size_t dofs, lower_nnz, prolongation_nnz;
    };

    struct Result {
        std::vector<LevelStats> hierarchy; // Q1 through the direct solve
        std::vector<Element> elements;
        std::vector<Vec> points, displacement;
        std::vector<double> temperature;
        std::size_t free_dofs = 0;
        int iterations = 0;
        double residual = 0, setup_seconds = 0, solve_seconds = 0;
    };

    Result solve(const Model& model, double tolerance = default_tolerance, int limit = 10000, int coarsest_dofs = 5000);
    std::array<Voigt, 27> stress(const Model& model, const Result& result, const Element& e);
    void write_vtu(const std::string& path, const Model& model, const Result& result);
} // namespace thermo
