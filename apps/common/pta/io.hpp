#pragma once

#include "core/vector.hpp"
#include "material_map.hpp"
#include "model/fom_definition.hpp"
#include "solver/solver.hpp"

#include <array>
#include <optional>
#include <span>
#include <string>

namespace mhs::app::pta {

    struct Input {
        mhs::solver::Study study;
        mhs::model::FomDefinition model;
        mhs::model::MeshSpec mesh;
        std::optional<MaterialMapInput> material_maps;
    };

    Input read_xml(const std::string& xml_path);

    // Every trace follows observation_times. With no traces, omit Result0DTransient.
    void write_xml(const std::string& input_path, const std::string& output_path,
        const std::array<std::size_t, 3>& shape, std::span<const double> node_temperature,
        const mhs::core::Vector<mhs::solver::OutputTrace>& observation_traces = {},
        std::span<const double> observation_times = {});

} // namespace mhs::app::pta
