#pragma once

#include "core/types.hpp"
#include "core/vector.hpp"
#include "model/types.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace mhs::model {
    struct Fom;
}

namespace mhs::app::pta {

    // A PTA layer that takes its cell properties from an imported MaterialMap.
    struct MaterialMapLayerRef {
        std::string id;
        int index = -1;
    };

    // One rdleq.materialmap.v1 layer: a five-property tuple per grid cell,
    // stored row-major as [j * columns + i], i along X and j along Y.
    struct MaterialMapLayer {
        std::string name;
        mhs::core::Vector<double> values;
    };

    // The shared XY grid and top-down layers of one rdleq.materialmap.v1 document.
    struct MaterialMap {
        std::string id;
        std::array<double, 2> x_bounds {}; // mm
        std::array<double, 2> y_bounds {}; // mm
        std::size_t columns = 0;
        std::size_t rows = 0;
        mhs::core::Vector<MaterialMapLayer> layers;
    };

    // Where one imported PTA layer places a MaterialMap layer in the compiled mesh.
    struct MaterialMapPlacement {
        mhs::model::MaterialId placeholder = mhs::core::invalid_id;
        std::size_t map = 0; // index into MaterialMapInput::maps
        std::size_t layer = 0; // index into maps[map].layers
        std::array<double, 2> origin {}; // SI position of grid corner (0, 0)
        std::array<double, 2> cell_size {}; // SI size of one grid cell
    };

    // Optional PTA content: parsed MaterialMap documents plus the layers that use them.
    struct MaterialMapInput {
        mhs::core::Vector<MaterialMap> maps;
        mhs::core::Vector<MaterialMapPlacement> placements;
    };

    // Parse one compact rdleq.materialmap.v1 JSON document.
    MaterialMap read_material_map(std::string_view json);

    // Replace the placeholder cell materials recorded while normalizing PTA
    // layers with constant properties read from each referenced grid cell.
    void apply_material_map(mhs::model::Fom& model, const MaterialMapInput& input);

} // namespace mhs::app::pta
