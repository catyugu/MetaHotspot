#include "compiler/fom_compiler.hpp"
#include "compiler/project_compiler.hpp"
#include "solver/assembler.hpp"
#include "solver/solver.hpp"
#include <gtest/gtest.h>

using namespace mhs;
using namespace mhs::model;

namespace {
    std::shared_ptr<const Fom> cube(bool split = false, bool interface_probe = false)
    {
        FomDefinition definition;
        MaterialSpec material;
        material.conductivity_x = material.conductivity_y = material.conductivity_z = "1";
        material.density = material.specific_heat = "1";
        definition.materials.push_back({"solid", material});
        definition.volumes = {{0, core::invalid_id, {{GeometryOperation::Add, {}, {1, 1, 1}}}}};
        definition.thermal_boundaries = {{{{Axis::X, 0, {0, 1, 0, 1}}}, DirichletBoundary {"400"}},
            {{{Axis::X, 1, {0, 1, 0, 1}}}, DirichletBoundary {"300"}}};
        if (interface_probe)
            definition.point_probes = {{"contact", 1, 0.75, 0.5}, {"exposed", 1, 0.25, 0.5}};
        return std::make_shared<const Fom>(compiler::compile_fom(
            definition, {{0, 1}, split ? core::Vector<double> {0, 0.5, 1} : core::Vector<double> {0, 1}, {0, 1}}));
    }

    std::shared_ptr<Erom> modal(bool left_open = true)
    {
        auto e = std::make_shared<Erom>();
        e->extent = {1, 1, 1};
        e->K = core::Matrix<double>(1, 1);
        e->C = core::Matrix<double>(1, 1);
        e->C(0, 0) = 2;
        e->B = core::Matrix<double>(1, 2);
        e->B(0, 0) = 1;
        e->B(0, 1) = 1;
        e->L = core::Matrix<double>(2, 1);
        e->L(0, 0) = 1;
        e->L(1, 0) = 0.5;
        e->Vb = core::Matrix<double>(left_open ? 2 : 1, 1);
        e->Vb(0, 0) = 1;
        const Facet left {Axis::X, -1, 0, {0, 1, 0, 1}};
        const Facet right {Axis::X, 1, 1, {0, 1, 0, 1}};
        if (left_open) {
            e->Vb(1, 0) = 1;
            e->facets.push_back(left);
            e->R.push_back(0.25);
            e->surfaces.push_back({"left", 1, 10, 0, 1});
        }
        const auto begin = static_cast<FacetId>(e->facets.size());
        e->facets.push_back(right);
        e->R.push_back(0.25);
        e->surfaces.push_back({"right", 1, 10, begin, begin + 1});
        e->sources = {{"first"}, {"second"}};
        e->f = {0};
        e->output_offset = {0, 140};
        e->outputs = {{"sensor", Vec3 {0.5, 0.25, 0.5}}, {"source mean", std::nullopt}};
        return e;
    }

    template <typename Asset> ComponentInstance instance(std::shared_ptr<Asset> asset, Vec3 at = {})
    {
        return {at, std::move(asset), {}, {}};
    }

    ComponentInstance instance(std::shared_ptr<Erom> asset, Vec3 at = {})
    {
        using expression::CompiledExpression;
        auto convection = [](double h, double ambient) {
            return Convection {CompiledExpression::make_constant(h), CompiledExpression::make_constant(ambient)};
        };
        BoundaryOverrides boundaries;
        if (asset->surfaces.size() == 2)
            boundaries.push_back(convection(2, 310));
        boundaries.push_back(convection(1, 330));
        return {at, std::move(asset), {}, std::move(boundaries)};
    }
} // namespace

TEST(Project, ComponentCountsAndSharedAssets)
{
    const auto empty = mhs::compiler::compile_project({});
    EXPECT_EQ(empty.dof_count(), 0u);
    EXPECT_THROW(solver::solve(empty), std::invalid_argument);
    auto fom = cube();
    auto erom = modal();
    for (const auto& [foms, eroms] : {std::pair {2, 0}, {0, 1}, {0, 2}, {1, 1}, {2, 2}}) {
        ProjectDefinition definition;
        for (int i = 0; i < foms; ++i)
            definition.components.push_back(instance(fom, {2.0 * i, 0, 0}));
        for (int i = foms; i < foms + eroms; ++i)
            definition.components.push_back(instance(erom, {2.0 * i, 0, 0}));
        const auto project = mhs::compiler::compile_project(std::move(definition));
        EXPECT_EQ(project.dof_count(), static_cast<std::size_t>(foms + eroms));
        EXPECT_TRUE(project.contacts().empty());
        const auto result = solver::solve(project);
        EXPECT_TRUE(result.converged);
        ASSERT_EQ(result.output_traces.size(), 2u * eroms);
        for (int i = 0; i < eroms; ++i) {
            EXPECT_EQ(result.output_traces[2 * i].name, "sensor");
            EXPECT_EQ(result.output_traces[2 * i].component, static_cast<std::size_t>(i + foms));
            EXPECT_EQ(result.output_traces[2 * i].output, 0u);
        }
    }
}

TEST(Project, MatchingAndNonmatchingFomContactConserveHeat)
{
    for (bool split : {false, true}) {
        const auto project
            = mhs::compiler::compile_project({{instance(cube()), instance(cube(split), {1, 0, 0})}, {{{0, 1}, 0.25}}});
        const auto count = split ? 2u : 1u;
        ASSERT_EQ(project.contacts().size(), count);
        solver::ProjectAssembler assembler(project);
        const core::Vector<double> t(project.dof_count(), 300.0);
        const auto& ops = assembler.assemble(t, 0);
        double area = 0;
        for (const auto& patch : project.contacts()) {
            area += patch.area;
            EXPECT_NEAR(patch.area, 1.0 / count, 1e-14);
        }
        EXPECT_NEAR(area, 1.0, 1e-14);
        EXPECT_NEAR(ops.K.coeff(0, 0), 2.8, 1e-14);
        for (std::size_t i = 1; i <= count; ++i)
            EXPECT_NEAR(ops.K.coeff(0, i), -0.8 / count, 1e-14);
        const auto result = solver::solve(project);
        const double heat = 100 / 2.25;
        ASSERT_TRUE(result.converged);
        EXPECT_NEAR(result.state[0], 400 - heat / 2, 1e-6);
        for (std::size_t i = 1; i <= count; ++i)
            EXPECT_NEAR(result.state[i], 300 + heat / 2, 1e-6);
        EXPECT_NEAR(0.8 * (result.state[0] - result.state[1]), heat, 1e-6);
    }
}

TEST(Project, PartialMixedContactUsesExposedBoundaryAndAbsoluteTemperature)
{
    const auto erom = modal();
    const auto project = mhs::compiler::compile_project(
        {{instance(cube(false, true), {7, 13, 19}), instance(erom, {8, 13.5, 19})}, {{{0, 1}, 0.25}}});
    ASSERT_EQ(project.contacts().size(), 1u);
    EXPECT_DOUBLE_EQ(project.contacts()[0].area, 0.5);
    EXPECT_EQ(project.output_position(1, 0), (Vec3 {8.5, 13.75, 19.5}));
    EXPECT_FALSE(project.output_position(1, 1));
    EXPECT_EQ(*erom->outputs[0].point, (Vec3 {0.5, 0.25, 0.5}));

    solver::ProjectAssembler assembler(project);
    const core::Vector<double> state {320, 320};
    const auto& ops = assembler.assemble(state, 0);
    EXPECT_NEAR(ops.K.coeff(0, 0), 2 + 1 + 0.5, 1e-13);
    EXPECT_NEAR(ops.K.coeff(0, 1), -0.5, 1e-13);
    EXPECT_NEAR(ops.K.coeff(1, 1), 0.5 + 2.0 / 3 + 0.8, 1e-13);
    EXPECT_NEAR(ops.f[0], 800 + 300, 1e-12);
    EXPECT_NEAR(ops.f[1], 310 * 2.0 / 3 + 330 * 0.8, 1e-12);
    EXPECT_NEAR(ops.C.coeff(1, 1), 2, 1e-13);

    const auto result = solver::solve(project);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.output_traces.size(), 4u);
    const auto& x = result.state;
    EXPECT_NEAR(result.output_traces[0].values[0], x[0] + 0.5 * (x[1] - x[0]), 1e-8);
    EXPECT_DOUBLE_EQ(result.output_traces[1].values[0], 300);
    EXPECT_NEAR(result.output_traces[2].values[0], x[1], 1e-12);
    EXPECT_NEAR(result.output_traces[3].values[0], 140 + 0.5 * x[1], 1e-12);
}

TEST(Project, EromContactUsesModalOuterProductsAndInstanceSchedules)
{
    auto left = modal();
    auto right = modal();
    // Two contact patches share the same pair of modal blocks.
    auto split = left->facets[1];
    left->facets[1].bounds[1] = split.bounds[0] = 0.5;
    left->facets.push_back(split);
    left->R.push_back(0.25);
    left->surfaces[1].end = 3;
    // Preserve the nontrivial modal outer-product coverage with a uniform
    // first basis column and independent second modes.
    for (auto* e : {left.get(), right.get()}) {
        e->K = core::Matrix<double>(2, 2);
        e->K(1, 1) = 1;
        e->C = core::Matrix<double>(2, 2);
        e->C(0, 0) = e->C(1, 1) = 2;
        e->B = core::Matrix<double>(2, 2);
        e->B(0, 0) = e->B(0, 1) = 1;
        e->B(1, 0) = 0.5;
        e->L = core::Matrix<double>(2, 2);
        e->L(0, 0) = e->L(1, 0) = 1;
        e->output_offset = {0, 0};
        e->f = {0, 0};
        e->Vb = core::Matrix<double>(e->facets.size(), 2);
        for (std::size_t i = 0; i < e->facets.size(); ++i)
            e->Vb(i, 0) = 1;
    }
    left->Vb(0, 1) = -1;
    left->Vb(1, 1) = left->Vb(2, 1) = 2;
    right->Vb(0, 1) = -3;
    right->Vb(1, 1) = 1;
    auto l = instance(left), r = instance(right, {1, 0, 0});
    l.powers = {[](double t) { return 7 * t; }};
    const auto project = mhs::compiler::compile_project({{l, r}, {}});
    ASSERT_EQ(project.contacts().size(), 2u);
    EXPECT_EQ(project.dof_count(), 4u);
    const core::Vector<double> state(4);
    solver::ProjectAssembler assembler(project);
    const auto& ops = assembler.assemble(state, 2);
    // A/Rsum=2 and the difference vector is (1, 2, -1, 3).
    EXPECT_DOUBLE_EQ(ops.K.coeff(0, 2), -2);
    EXPECT_DOUBLE_EQ(ops.K.coeff(0, 3), 6);
    EXPECT_DOUBLE_EQ(ops.K.coeff(1, 2), -4);
    EXPECT_DOUBLE_EQ(ops.K.coeff(1, 3), 12);
    EXPECT_DOUBLE_EQ(ops.K.coeff(3, 1), 12);
    EXPECT_NEAR(ops.K.coeff(0, 0), 2 + 4.0 / 3, 1e-13);
    EXPECT_NEAR(ops.K.coeff(1, 1), 1 + 8 + 4.0 / 3, 1e-13);
    EXPECT_NEAR(ops.K.coeff(2, 2), 2 + 0.8, 1e-13);
    EXPECT_NEAR(ops.K.coeff(3, 3), 1 + 18 + 0.8, 1e-13);
    EXPECT_NEAR(ops.f[0], 14 + 310 * 4.0 / 3, 1e-12);
    EXPECT_NEAR(ops.f[1], 7 - 310 * 4.0 / 3, 1e-12);
    EXPECT_NEAR(ops.f[2], 330 * 0.8, 1e-12);
    EXPECT_NEAR(ops.f[3], 330 * 0.8, 1e-12);
    const auto& next = assembler.assemble(state, 3);
    EXPECT_EQ(next.K.nnz(), 16u);
    EXPECT_DOUBLE_EQ(next.K.coeff(1, 3), 12);
    EXPECT_NEAR(next.f[0], 21 + 310 * 4.0 / 3, 1e-12);
    EXPECT_NEAR(next.f[1], 10.5 - 310 * 4.0 / 3, 1e-12);
    EXPECT_NEAR(next.f[2], 330 * 0.8, 1e-12);
    EXPECT_NEAR(next.f[3], 330 * 0.8, 1e-12);
}

TEST(Project, UntrainedContactKeepsTheEnvironment)
{
    const auto project
        = mhs::compiler::compile_project({{instance(cube()), instance(modal(false), {1, 0, 0})}, {}});
    EXPECT_TRUE(project.contacts().empty());
    const auto result = solver::solve(project);
    EXPECT_NEAR(result.state[0], 350, 1e-7);
}

TEST(Project, RejectsOverlappingContactsAndInvalidInterfaceGroups)
{
    const auto fom = cube();
    EXPECT_THROW(
        mhs::compiler::compile_project({{instance(fom), instance(fom, {1, 0, 0}), instance(fom, {1, 0.2, 0})}, {}}),
        std::invalid_argument);
    auto e = modal();
    e->surfaces[1].begin = 0;
    EXPECT_THROW(mhs::compiler::compile_project({{instance(e)}, {}}), std::invalid_argument);
}
