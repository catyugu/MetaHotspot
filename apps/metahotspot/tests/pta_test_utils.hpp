#pragma once
// Existing PTA fixtures exercise translation, compilation and presentation together.
#include "compiler/fom_compiler.hpp"

#include "postprocess.hpp"
#include "pta/definition.hpp"
#include "pta/io.hpp"
namespace test_pta {
    inline mhs::model::SurfaceRegion face_region(mhs::model::Axis axis, double coordinate, mhs::model::Rect rectangle)
    {
        return {axis, coordinate, rectangle};
    }

    struct Model : mhs::model::Fom {
        struct {
            mhs::core::Vector<mhs::model::Vec3> points;
            std::array<std::size_t, 3> cartesian_shape {};
        } output;
    };
    inline Model compile_fom(const mhs::model::FomDefinition& d, const mhs::model::MeshSpec& mesh)
    {
        Model m;
        static_cast<mhs::model::Fom&>(m) = mhs::compiler::compile_fom(d, mesh);
        m.output.cartesian_shape = {mesh.x_vertices.size(), mesh.y_vertices.size(), mesh.z_vertices.size()};
        for (double x : mesh.x_vertices)
            for (double y : mesh.y_vertices)
                for (double z : mesh.z_vertices)
                    m.output.points.push_back({x, y, z});
        return m;
    }
    inline Model compile_fom(mhs::app::pta::Definition d)
    {
        mhs::app::pta::normalize(d);
        Model m = compile_fom(d.model, d.mesh);
        if (d.material_maps)
            mhs::app::pta::apply_material_map(m, *d.material_maps);
        return m;
    }
    inline Model compile_fom(const mhs::app::pta::Input& input)
    {
        Model m = compile_fom(input.model, input.mesh);
        if (input.material_maps)
            mhs::app::pta::apply_material_map(m, *input.material_maps);
        return m;
    }
    inline auto interpolate_cell_to_node(const Model& m, std::span<const double> t, double time)
    {
        return mhs::app::postprocess::interpolate_cell_to_node(m, t, time);
    }
}
