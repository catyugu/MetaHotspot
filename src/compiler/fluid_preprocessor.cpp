#include "compiler/fluid_preprocessor.hpp"
#include "compiler/fluid_physics.hpp"
#include "core/csr_ops.hpp"
#include "core/vector.hpp"
#include "linear/solver.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace mhs::compiler::fluid {
    void build_domain(mhs::model::Fom& model, const mhs::core::Vector<mhs::model::FluidBoundarySpec>& boundaries,
        const mhs::core::Vector<mhs::core::EntityIndex>& facet_boundary_tags,
        const mhs::core::Vector<double>& initial_viscosity)
    {
        using namespace mhs::core;
        using namespace mhs::model;
        constexpr double density_tolerance = 1e-12;
        constexpr double prescribed_tolerance = 1e-12;
        constexpr double conservation_tolerance = 1e-6;

        auto& fluid = model.fluid;
        const auto& mesh = model.mesh;
        fluid = {};
        fluid.global_to_fluid.assign(mesh.cell_count(), invalid_id);
        Vector<CellId> fluid_to_global;
        Vector<double> viscosity;
        for (std::size_t c = 0; c < mesh.cell_count(); ++c) {
            const auto mat = model.cell_material[c];
            if (model.material_table[mat].kind != MaterialKind::Fluid)
                continue;
            if (!std::isfinite(initial_viscosity[mat]) || initial_viscosity[mat] <= 0)
                throw std::invalid_argument("fluid viscosity must be finite and positive");
            fluid.global_to_fluid[c] = static_cast<FluidCellId>(fluid_to_global.size());
            fluid_to_global.push_back(static_cast<CellId>(c));
            viscosity.push_back(initial_viscosity[mat]);
        }
        const auto n = fluid_to_global.size();
        detail::checked_sparse_size(n);
        if (n == 0) {
            fluid.global_to_fluid.clear();
            return;
        }
        fluid.density.resize(n);
        fluid.interface_heat_transfer_factor.resize(n);
        auto fluid_neighbor = [&](FluidCellId i, std::size_t axis, int sign) {
            const auto cell = mesh.neighbor(fluid_to_global[i], axis, sign);
            return cell == invalid_id ? invalid_id : fluid.global_to_fluid[cell];
        };
        auto for_each_positive_edge = [&](const auto& visit) {
            for (FluidCellId i = 0; i < n; ++i)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    if (const auto j = fluid_neighbor(i, axis, 1); j != invalid_id)
                        visit(i, j, axis);
        };

        mhs::core::Vector<Vec3> extents(n);
        // A run begins at a fluid cell with no fluid neighbor in the negative direction.
        for (std::size_t axis = 0; axis < 3; ++axis)
            for (FluidCellId i = 0; i < n; ++i) {
                if (fluid_neighbor(i, axis, -1) != invalid_id)
                    continue;
                auto last = i;
                for (auto next = fluid_neighbor(last, axis, 1); next != invalid_id;
                    next = fluid_neighbor(last, axis, 1))
                    last = next;
                const double lo = mesh.cell(fluid_to_global[i]).min[axis];
                const double hi = mesh.cell(fluid_to_global[last]).max[axis];
                for (auto j = i; j != invalid_id; j = fluid_neighbor(j, axis, 1))
                    extents[j][axis] = hi - lo;
            }
        Vector<double> mobility(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto lengths = extents[i];
            std::sort(lengths.begin(), lengths.end());
            double w = lengths[0], h = lengths[1], diameter = 2 * w * h / (w + h);
            fluid.interface_heat_transfer_factor[i] = nusselt_rectangular(w, h) / diameter;
            mobility[i] = diameter * diameter / (2 * f_re_rectangular(w, h) * viscosity[i]);
            const auto c = fluid_to_global[i];
            const auto p = mesh.cell(c).center();
            fluid.density[i] = model.material_table[model.cell_material[c]].rho.eval(
                {p[0], p[1], p[2], model.reference_temperature, 0});
            if (!std::isfinite(fluid.density[i]) || fluid.density[i] <= 0)
                throw std::invalid_argument("fluid reference density must be finite and positive");
            if (!std::isfinite(mobility[i]) || mobility[i] <= 0)
                throw std::invalid_argument("fluid mobility must be finite and positive");
        }

        // Normalize each connected region to one reference density. Density
        // gradients cannot be represented by the frozen incompressible model.
        Vector<EntityIndex> component(n, invalid_id);
        Vector<FluidCellId> roots, queue;
        for (FluidCellId root = 0; root < n; ++root) {
            if (component[root] != invalid_id)
                continue;
            const auto id = static_cast<EntityIndex>(roots.size());
            roots.push_back(root);
            queue.clear();
            queue.push_back(root);
            component[root] = id;
            const double rho = fluid.density[root];
            for (std::size_t k = 0; k < queue.size(); ++k) {
                const auto i = queue[k];
                if (std::abs(fluid.density[i] - rho) > density_tolerance * std::max(fluid.density[i], rho))
                    throw std::invalid_argument("connected fluid cells require a uniform reference density");
                fluid.density[i] = rho;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    for (int sign : {-1, 1})
                        if (const auto j = fluid_neighbor(i, axis, sign);
                            j != invalid_id && component[j] == invalid_id) {
                            component[j] = id;
                            queue.push_back(j);
                        }
            }
        }

        // The canonical facets retain their identity even when thermal
        // boundaries subdivide a hydraulic inlet or outlet.
        Vector<double> total_area(boundaries.size(), 0);
        Vector<unsigned char> anchored(roots.size(), 0);
        Vector<double> reference_pressure(roots.size(), 0);
        for (FacetId id = 0; id < mesh.exterior_facets.size(); ++id) {
            const auto tag = facet_boundary_tags[id];
            if (tag >= boundaries.size())
                continue;
            const auto& facet = mesh.exterior_facets[id];
            const auto i = fluid.global_to_fluid[facet.owner];
            if (i == invalid_id)
                continue;
            const auto c = component[i];
            const double temperature = std::visit(
                [&](const auto& bc) {
                    using T = std::decay_t<decltype(bc)>;
                    if constexpr (std::is_same_v<T, MassFlowInlet>) {
                        if (!std::isfinite(bc.mass_flow_rate))
                            throw std::invalid_argument("mass flow rate must be finite");
                    }
                    else {
                        if (!std::isfinite(bc.pressure))
                            throw std::invalid_argument("fluid pressure must be finite");
                        if (!anchored[c]) {
                            reference_pressure[c] = bc.pressure;
                            anchored[c] = 1;
                        }
                    }
                    if constexpr (std::is_same_v<T, PressureOutlet>)
                        return model.reference_temperature;
                    else
                        return bc.temperature.value_or(model.reference_temperature);
                },
                boundaries[tag].condition);
            if (!std::isfinite(temperature))
                throw std::invalid_argument("fluid inflow temperature must be finite");
            fluid.boundary_fluxes.push_back({id, 0, temperature});
            total_area[tag] += facet.geometry.area();
        }

        // A resistive inlet has one pressure unknown shared by all its facets.
        constexpr std::size_t no_pump = std::numeric_limits<std::size_t>::max();
        Vector<std::size_t> pump_dof(boundaries.size(), no_pump);
        std::size_t system_size = n;
        for (std::size_t tag = 0; tag < boundaries.size(); ++tag) {
            const auto* inlet = std::get_if<PressureInlet>(&boundaries[tag].condition);
            if (!inlet)
                continue;
            if (!std::isfinite(inlet->pump_resistance) || inlet->pump_resistance < 0)
                throw std::invalid_argument("pressure inlet PumpResistance must be finite and nonnegative");
            if (inlet->pump_resistance > 0 && total_area[tag] > 0)
                pump_dof[tag] = system_size++;
        }
        detail::checked_sparse_size(system_size);

        // Shift pressure separately in each region and at each pump. All
        // pressure differences across pump connections include these offsets.
        Vector<double> offset(system_size, 0);
        for (std::size_t i = 0; i < n; ++i)
            offset[i] = reference_pressure[component[i]];
        for (std::size_t tag = 0; tag < boundaries.size(); ++tag)
            if (const auto port = pump_dof[tag]; port != no_pump)
                offset[port] = std::get<PressureInlet>(boundaries[tag].condition).pressure;

        Vector<double> diagonal(system_size, 0), rhs(system_size, 0);
        Vector<Triplet<double>> entries;
        Vector<Vec3> conductance(n);
        auto connect = [&](std::size_t i, std::size_t j, double g) {
            diagonal[i] += g;
            diagonal[j] += g;
            entries.emplace_back(static_cast<SparseIndex>(i), static_cast<SparseIndex>(j), -g);
            entries.emplace_back(static_cast<SparseIndex>(j), static_cast<SparseIndex>(i), -g);
        };
        for_each_positive_edge([&](FluidCellId i, FluidCellId j, std::size_t axis) {
            const auto left = fluid_to_global[i], right = fluid_to_global[j];
            const double g = mesh.cell(left).face_area(axis)
                / ((mesh.cell_width(left, axis) / 2) / mobility[i] + (mesh.cell_width(right, axis) / 2) / mobility[j]);
            conductance[i][axis] = g;
            connect(i, j, g);
        });

        Vector<double> boundary_conductance(fluid.boundary_fluxes.size(), 0);
        Vector<double> prescribed_balance(roots.size(), 0), prescribed_scale(roots.size(), 0);
        for (std::size_t t = 0; t < fluid.boundary_fluxes.size(); ++t) {
            auto& flux = fluid.boundary_fluxes[t];
            const auto& face = mesh.exterior_facets[flux.facet];
            const auto& facet = face.geometry;
            const auto tag = facet_boundary_tags[flux.facet];
            const auto i = fluid.global_to_fluid[face.owner];
            std::visit(
                [&](const auto& bc) {
                    using T = std::decay_t<decltype(bc)>;
                    if constexpr (std::is_same_v<T, MassFlowInlet>) {
                        flux.volume_flux = -bc.mass_flow_rate * (facet.area() / total_area[tag]) / fluid.density[i];
                        rhs[i] -= flux.volume_flux;
                        prescribed_balance[component[i]] += flux.volume_flux;
                        prescribed_scale[component[i]] += std::abs(flux.volume_flux);
                    }
                    else {
                        const auto axis = static_cast<std::size_t>(facet.axis);
                        const double g = facet.area() * mobility[i] / (mesh.cell_width(face.owner, axis) / 2);
                        boundary_conductance[t] = g;
                        if (const auto port = pump_dof[tag]; port != no_pump) {
                            connect(i, port, g);
                            const double load = g * (offset[port] - offset[i]);
                            rhs[i] += load;
                            rhs[port] -= load;
                        }
                        else {
                            diagonal[i] += g;
                            rhs[i] += g * (bc.pressure - offset[i]);
                        }
                    }
                },
                boundaries[tag].condition);
        }
        for (std::size_t tag = 0; tag < boundaries.size(); ++tag)
            if (const auto port = pump_dof[tag]; port != no_pump)
                diagonal[port] += 1.0 / std::get<PressureInlet>(boundaries[tag].condition).pump_resistance;

        // A pure-flux region has a pressure nullspace. Eliminate one gauge
        // exactly; an undriven region can fix all its pressures to zero.
        Vector<unsigned char> fixed(system_size, 0);
        for (std::size_t c = 0; c < roots.size(); ++c) {
            if (anchored[c])
                continue;
            if (std::abs(prescribed_balance[c]) > prescribed_tolerance * prescribed_scale[c])
                throw std::invalid_argument("fluid region without pressure boundary has unbalanced prescribed flow");
            fixed[roots[c]] = 1;
        }
        for (std::size_t i = 0; i < n; ++i)
            if (!anchored[component[i]] && prescribed_scale[component[i]] == 0)
                fixed[i] = 1;
        std::erase_if(entries, [&](const auto& e) { return fixed[e.row] || fixed[e.col]; });

        // Symmetric diagonal scaling preserves the SPD system and makes the
        // pressure solve independent of the absolute scale of conductances.
        double rhs_scale = 0;
        for (std::size_t i = 0; i < system_size; ++i) {
            if (fixed[i]) {
                rhs[i] = 0;
                diagonal[i] = 1;
            }
            if (!std::isfinite(diagonal[i]) || diagonal[i] <= 0 || !std::isfinite(rhs[i]))
                throw std::runtime_error("invalid fluid pressure system");
            diagonal[i] = std::sqrt(diagonal[i]);
            rhs[i] /= diagonal[i];
            rhs_scale = std::max(rhs_scale, std::abs(rhs[i]));
        }
        Vector<double> pressure(system_size, 0);
        if (rhs_scale > 0) {
            for (auto& e : entries)
                e.value = e.value / diagonal[e.row] / diagonal[e.col];
            for (std::size_t i = 0; i < system_size; ++i) {
                entries.emplace_back(static_cast<SparseIndex>(i), static_cast<SparseIndex>(i), 1.0);
                rhs[i] /= rhs_scale;
            }
            auto matrix = build_csr(system_size, system_size, std::move(entries));
            auto solver = mhs::linear::create_solver({mhs::linear::SolverType::Amg, {1e-10, 1000}});
            solver->compute(matrix.view());
            if (!solver->solve(rhs, pressure).success)
                throw std::runtime_error("fluid pressure solve failed");
            for (std::size_t i = 0; i < system_size; ++i)
                pressure[i] = pressure[i] * (rhs_scale / diagonal[i]);
        }

        // Verify conservation from the reconstructed face fluxes, including
        // the eliminated gauge row and each shared pump's continuity equation.
        Vector<double> balance(system_size, 0), incident(system_size, 0);
        auto add_flux = [&](std::size_t i, double q) {
            if (!std::isfinite(q))
                throw std::runtime_error("nonfinite fluid face flux");
            balance[i] += q;
            incident[i] += std::abs(q);
        };
        for_each_positive_edge([&](FluidCellId i, FluidCellId j, std::size_t axis) {
            const double q = conductance[i][axis] * (pressure[i] - pressure[j]);
            conductance[i][axis] = q;
            add_flux(i, q);
            add_flux(j, -q);
        });
        for (std::size_t t = 0; t < fluid.boundary_fluxes.size(); ++t) {
            auto& flux = fluid.boundary_fluxes[t];
            const auto i = fluid.global_to_fluid[mesh.exterior_facets[flux.facet].owner];
            const auto tag = facet_boundary_tags[flux.facet];
            std::visit(
                [&](const auto& bc) {
                    using T = std::decay_t<decltype(bc)>;
                    if constexpr (!std::is_same_v<T, MassFlowInlet>) {
                        const auto port = pump_dof[tag];
                        if (port == no_pump)
                            flux.volume_flux = boundary_conductance[t] * (pressure[i] + (offset[i] - bc.pressure));
                        else {
                            flux.volume_flux = boundary_conductance[t]
                                * ((pressure[i] - pressure[port]) + (offset[i] - offset[port]));
                            add_flux(port, -flux.volume_flux);
                        }
                    }
                },
                boundaries[tag].condition);
            add_flux(i, flux.volume_flux);
        }
        for (std::size_t tag = 0; tag < boundaries.size(); ++tag)
            if (const auto port = pump_dof[tag]; port != no_pump)
                add_flux(port, pressure[port] / std::get<PressureInlet>(boundaries[tag].condition).pump_resistance);

        Vector<double> region_scale(roots.size(), 0);
        for (std::size_t i = 0; i < n; ++i)
            region_scale[component[i]] = std::max(region_scale[component[i]], incident[i]);
        for (std::size_t i = 0; i < system_size; ++i) {
            const double scale = i < n ? region_scale[component[i]] : incident[i];
            if (!std::isfinite(balance[i]) || !std::isfinite(scale)
                || std::abs(balance[i]) > conservation_tolerance * scale)
                throw std::runtime_error("fluid face fluxes do not conserve volume");
        }
        fluid.positive_face_flux = std::move(conductance);
    }
} // namespace mhs::compiler::fluid
