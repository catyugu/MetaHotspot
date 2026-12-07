#pragma once

#include "core/vector.hpp"
#include "model/surface.hpp"
#include "model/types.hpp"

namespace mhs::model {

    struct FluidBoundaryFlux {
        FacetId facet;
        double volume_flux; // m^3/s, positive outward
        double inflow_temperature; // exterior fluid temperature, used on inflow
    };

    struct FluidModel {
        // Empty for a solid-only model; otherwise indexed by CellId.
        mhs::core::Vector<FluidCellId> global_to_fluid;

        // Indexed by FluidCellId. Frozen density is constant in each connected
        // fluid region and is shared by heat capacity and mass transport.
        mhs::core::Vector<double> density;

        // Signed volume flux (m^3/s) along X+, Y+, Z+; zero at impermeable faces.
        mhs::core::Vector<Vec3> positive_face_flux;
        mhs::core::Vector<FluidBoundaryFlux> boundary_fluxes;

        // Nu / hydraulic_diameter for each fluid cell. The thermal assembly
        // evaluates h = factor * k_fluid at the current temperature.
        mhs::core::Vector<double> interface_heat_transfer_factor;
    };

} // namespace mhs::model
