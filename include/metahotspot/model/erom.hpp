#pragma once

#include "core/matrix.hpp"
#include "model/surface.hpp"
#include <optional>
#include <string>

namespace mhs::model {
    struct EromSource {
        std::string name;
    };

    struct EromOutput {
        std::string name;
        std::optional<Vec3> point; // component coordinates; absent for averaged outputs
    };

    struct EromSurface {
        std::string name;
        double minimum, maximum;
        FacetId begin, end; // contiguous range in facets, R and Vb
    };

    struct Erom {
        Vec3 extent {}; // local AABB is [0, extent]

        core::Matrix<double> K, C, B, L, Vb;
        core::Vector<double> f; // projected fixed thermal load
        core::Vector<double> output_offset; // affine temperature reconstruction offset
        core::Vector<Facet> facets; // indexed by Vb row
        core::Vector<double> R; // area-specific half-cell resistance, indexed by facet
        core::Vector<EromSurface> surfaces; // indexed by instance boundary group
        core::Vector<EromSource> sources;
        core::Vector<EromOutput> outputs;
        double reference_temperature = 300;
    };

    void validate_erom(const Erom& erom);
} // namespace mhs::model
