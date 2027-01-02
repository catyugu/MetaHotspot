#include "compiler/fom_compiler.hpp"
#include "compiler/project_compiler.hpp"
#include "output/vtu.hpp"
#include "postprocess.hpp"
#include "pta/io.hpp"
#include "solver/solver.hpp"
#include "thermo.hpp"
#include <filesystem>
#include <iostream>
#include <memory>

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::cerr << "Usage: metahotspot-thermoelasticity project.xml mechanics.xml output-directory\n";
        return 1;
    }
    try {
        auto input = mhs::app::pta::read_xml(argv[1]);
        auto compiled = mhs::compiler::compile_fom(input.model, input.mesh);
        // Material maps replace placeholder IDs with thermal property IDs.
        auto mechanics = thermo::read_model(argv[2], input.model, compiled);
        if (input.material_maps)
            mhs::app::pta::apply_material_map(compiled, *input.material_maps);
        auto fom = std::make_shared<const mhs::model::Fom>(std::move(compiled));
        auto project = mhs::compiler::compile_project({{{{}, fom, {}, {}}}, {}});
        mhs::solver::SolveOptions options;
        options.store_snapshot_states = mechanics.has_value();
        auto heat = mhs::solver::solve(project, input.study, {}, options);
        if (!heat.converged)
            throw std::runtime_error("Thermal solve did not converge");
        std::filesystem::path directory(argv[3]);
        std::filesystem::create_directories(directory);
        if (!mechanics) {
            mhs::app::output::write_vtu((directory / "temperature.vtu").string(), fom->mesh, heat.state);
            return 0;
        }
        const auto cells = fom->mesh.cell_count();
        const auto count = heat.snapshot_times.size();
        if (!count || heat.snapshot_states.size() != count * cells)
            throw std::runtime_error("Incomplete thermal snapshots");
        thermo::solve(
            *mechanics, fom->mesh, count,
            [&](std::size_t i) {
                auto state = std::span<const double>(heat.snapshot_states).subspan(i * cells, cells);
                return mhs::app::postprocess::interpolate_cell_to_node(*fom, state, heat.snapshot_times[i]);
            },
            [&](std::size_t i, const thermo::Result& result) {
                auto path = directory / ("stress_" + std::to_string(i) + ".vtu");
                thermo::write_vtu(path.string(), *mechanics, result, heat.snapshot_times[i]);
            });
    }
    catch (const std::exception& e) {
        std::cerr << "Thermoelasticity: " << e.what() << '\n';
        return 1;
    }
}
