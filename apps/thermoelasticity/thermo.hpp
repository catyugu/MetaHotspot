#pragma once
#include "model/fom.hpp"
#include "model/fom_definition.hpp"
#include <array>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace thermo {
    using Vec = std::array<double, 3>;
    using Index = std::array<int, 3>;
    using Voigt = std::array<double, 6>; // xx yy zz yz xz xy, engineering shear strain
    using Matrix = std::array<Voigt, 6>;

    struct Material {
        Matrix stiffness;
        Voigt alpha;
        Voigt thermal_strain(double delta) const;
    };

    struct Fix {
        Index lower, upper;
        std::array<std::optional<double>, 3> displacement;
    };

    enum class Order { Linear = 1, Quadratic = 2 };
    struct Model {
        Order order;
        double reference;
        std::vector<Material> materials;
        std::vector<int> region; // mechanical material per FOM cell, -1 for fluid
        std::vector<Fix> constraints;
    };

    struct Element {
        std::array<int, 27> nodes; // x fastest
        int region;
        std::size_t cell;
    };

    struct Result {
        std::vector<Element> elements;
        std::vector<Vec> points, displacement;
        std::vector<double> temperature;
    };

    std::optional<Model> read_model(const char* path, const mhs::model::FomDefinition&, const mhs::model::Fom&);
    using Temperatures = std::function<mhs::core::Vector<double>(std::size_t)>;
    using Output = std::function<void(std::size_t, const Result&)>;
    void solve(const Model&, const mhs::model::ConformalMesh&, std::size_t count, const Temperatures&, const Output&);
    std::array<Voigt, 27> stress(const Model&, const Result&, const Element&);
    void write_vtu(const std::string&, const Model&, const Result&, double time);
}
