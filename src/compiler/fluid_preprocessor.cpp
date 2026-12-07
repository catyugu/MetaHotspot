#include "compiler/fluid_preprocessor.hpp"
#include "fluid_solver.hpp"
#include "core/csr_matrix.hpp"

#include <type_traits>

namespace mhs::compiler::fluid {
    void build_domain(mhs::model::Fom& model, const mhs::core::Vector<mhs::model::FluidBoundarySpec>& boundaries,
        const mhs::core::Vector<mhs::core::EntityIndex>& facet_boundary_tags,
        const mhs::core::Vector<double>& initial_viscosity)
    {
        using namespace mhs::core;
        using namespace mhs::model;
        auto& fluid = model.fluid;
        const auto& mesh = model.mesh;
        fluid = {};
        fluid.global_to_fluid.assign(mesh.cell_count(), invalid_id);
        for (CellId c = 0; c < mesh.cell_count(); ++c) {
            if (model.material_table[model.cell_material[c]].kind != MaterialKind::Fluid)
                continue;
            fluid.global_to_fluid[c] = static_cast<FluidCellId>(fluid.fluid_to_global.size());
            fluid.fluid_to_global.push_back(c);
        }
        const auto n = fluid.fluid_to_global.size();
        if (!n) {
            fluid.global_to_fluid.clear();
            return;
        }
        detail::checked_sparse_size(n + boundaries.size());
        std::vector<HydraulicCell> cells;
        cells.reserve(n);
        for (const auto c : fluid.fluid_to_global) {
            const auto geometry = mesh.cell(c);
            const auto material = model.cell_material[c];
            const auto p = geometry.center();
            const double rho = model.material_table[material].rho.eval(
                {p[0], p[1], p[2], model.reference_temperature, 0});
            HydraulicCell cell {geometry.size(), {}, initial_viscosity[material], rho};
            for (std::size_t a = 0; a < 3; ++a)
                for (int s : {-1, 1}) {
                    const auto j = mesh.neighbor(c, a, s);
                    const auto id = j == invalid_id ? invalid_id : fluid.global_to_fluid[j];
                    cell.neighbors[2 * a + (s > 0)] = id == invalid_id ? -1 : static_cast<int>(id);
                }
            cells.push_back(cell);
        }
        std::vector<HydraulicPort> ports;
        ports.reserve(boundaries.size());
        for (const auto& boundary : boundaries)
            ports.push_back(std::visit(
                [](const auto& bc) -> HydraulicPort {
                    using T = std::decay_t<decltype(bc)>;
                    if constexpr (std::is_same_v<T, MassFlowInlet>)
                        return {PortKind::MassFlow, bc.mass_flow_rate, 0};
                    else if constexpr (std::is_same_v<T, PressureInlet>)
                        return {PortKind::Pressure, bc.pressure, bc.pump_resistance};
                    else
                        return {PortKind::Pressure, bc.pressure, 0};
                },
                boundary.condition));
        std::vector<HydraulicPatch> patches;
        Vector<FacetId> facet_ids;
        for (FacetId id = 0; id < mesh.exterior_facets.size(); ++id) {
            const auto tag = facet_boundary_tags[id];
            const auto& facet = mesh.exterior_facets[id];
            const auto cell = fluid.global_to_fluid[facet.owner];
            if (cell == invalid_id || tag >= boundaries.size())
                continue;
            const int side = 2 * static_cast<int>(facet.geometry.axis) + (facet.geometry.normal > 0);
            patches.push_back({static_cast<int>(cell), side, static_cast<int>(tag), facet.geometry.area()});
            facet_ids.push_back(id);
        }
        auto flow = solve_hydraulics(cells, ports, patches);
        fluid.positive_mass_flux.assign(flow.positive_mass_flux.begin(), flow.positive_mass_flux.end());
        fluid.wall_resistance_length.assign(flow.wall_resistance_length.begin(), flow.wall_resistance_length.end());
        fluid.cell_mass.assign(flow.cell_mass.begin(), flow.cell_mass.end());
        for (std::size_t i = 0; i < patches.size(); ++i) {
            const auto id = facet_ids[i];
            const auto& condition = boundaries[facet_boundary_tags[id]].condition;
            const double mass = flow.boundary_mass_flux[i];
            const double temperature = std::visit(
                [&](const auto& bc) {
                    using T = std::decay_t<decltype(bc)>;
                    if constexpr (std::is_same_v<T, PressureOutlet>)
                        return model.reference_temperature;
                    else
                        return bc.temperature.value_or(model.reference_temperature);
                },
                condition);
            fluid.boundary_terms.push_back({mesh.exterior_facets[id].owner, mass, temperature});
        }
    }
} // namespace mhs::compiler::fluid
