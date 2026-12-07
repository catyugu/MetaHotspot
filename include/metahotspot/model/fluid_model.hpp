#pragma once

#include "core/vector.hpp"
#include "model/surface.hpp"
#include "model/types.hpp"

namespace mhs::model {

    struct FluidBoundaryTerm {
        CellId cell;
        double mass_flow_rate; // kg/s, negative for inflow
        double inlet_temperature; // used for inflow only
    };

    struct FluidModel {
        // Runtime topology. fluid_to_global enables fluid-only assembly;
        // global_to_fluid also acts as the fluid membership map.
        mhs::core::Vector<CellId> fluid_to_global;
        mhs::core::Vector<FluidCellId> global_to_fluid;

        // Frozen conservative mass flux (kg/s) along X+, Y+, Z+.
        // A missing fluid neighbor carries zero flux.
        mhs::core::Vector<Vec3> positive_mass_flux;

        // Fluid mass (kg) at the incompressible reference density.
        mhs::core::Vector<double> cell_mass;

        // Wall-normal resistance length (m) per axis; divide by the local
        // fluid conductivity to obtain the unit-area thermal resistance.
        mhs::core::Vector<Vec3> wall_resistance_length;

        // Frozen transport contributions from exterior facets.
        mhs::core::Vector<FluidBoundaryTerm> boundary_terms;
    };

} // namespace mhs::model
