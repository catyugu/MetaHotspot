#pragma once

#include <array>
#include <span>
#include <vector>

namespace mhs::compiler::fluid {
    struct HydraulicCell {
        std::array<double, 3> width;
        std::array<int, 6> neighbors; // negative/positive side per axis, -1 at wall or port
        double viscosity;
        double density;
    };

    enum class PortKind { Pressure, MassFlow };
    struct HydraulicPort {
        PortKind kind;
        double value; // Pa or kg/s into domain
        double pump_resistance; // Pa s/m^3, pressure ports only
    };
    struct HydraulicPatch {
        int cell, side, port;
        double area;
    };
    struct HydraulicResult {
        std::vector<std::array<double, 3>> positive_mass_flux;
        std::vector<std::array<double, 3>> wall_resistance_length;
        std::vector<double> cell_mass;
        std::vector<double> boundary_mass_flux; // outward per input patch
    };
    HydraulicResult solve_hydraulics(std::span<const HydraulicCell> cells,
        std::span<const HydraulicPort> ports, std::span<const HydraulicPatch> patches);
}
