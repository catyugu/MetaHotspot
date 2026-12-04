#include "compiler/fom_compiler.hpp"
#include "compiler/project_compiler.hpp"
#include "erom/extraction.hpp"
#include "io/erom.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <numeric>
#include <stdexcept>

using namespace mhs;
using namespace mhs::model;
using namespace mhs::app::erom;

namespace {
    const MeshSpec mesh {{0, 1, 2, 3}, {0, 0.5, 1}, {0, 1}};

    FomDefinition fixture()
    {
        FomDefinition definition;
        definition.reference_temperature = 295;
        definition.materials = {{"solid", {MaterialKind::Solid, "2", "2", "2", "1", "4", {}}}, {"unused", {}}};
        definition.sources = {{"heater A", "5"}, {"heater B", "8"}};
        for (SourceId i = 0; i < 3; ++i) {
            const double x = i;
            definition.volumes.push_back(
                {0, i == 1 ? core::invalid_id : i / 2, {{GeometryOperation::Add, {x, 0, 0}, {x + 1, 1, 1}}}});
        }
        definition.thermal_boundaries = {
            {{{Axis::X, 0, {0, 1, 0, 1}}}, ConvectionBoundary {"3", "299"}, "upstream"},
            {{{Axis::X, 3, {0, 1, 0, 1}}}, ConvectionBoundary {"4", "302"}},
        };
        definition.point_probes = {{"off center", 1.2, 0.5, 0.5}};
        return definition;
    }

    const HtcRanges ranges {{0, {1, 1e4}}, {1, {2, 9}}};
    constexpr double tolerance = 1e-6;

    std::filesystem::path xml_path()
    {
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        auto dir = std::filesystem::current_path() / "mhs_test_erom" / test->name();
        std::filesystem::create_directories(dir);
        return dir / "package.xml";
    }

    solver::SolveOptions accurate_options()
    {
        solver::SolveOptions opts;
        opts.time_tolerance = 1e-8;
        opts.max_time_step = 0.02;
        opts.linear_tolerance = 1e-11;
        opts.nonlinear_relative_tolerance = 1e-10;
        return opts;
    }

    void expect_asset(const Erom& e)
    {
        ASSERT_EQ(e.K.rows(), 3u);
        ASSERT_EQ(e.C.rows(), 3u);
        ASSERT_EQ(e.Vb.rows(), 4u);
        ASSERT_EQ(e.B.cols(), 2u);
        ASSERT_EQ(e.L.rows(), 3u);
        EXPECT_EQ(e.extent, (Vec3 {3, 1, 1}));
        ASSERT_EQ(e.surfaces.size(), 2u);
        ASSERT_EQ(e.facets.size(), 4u);
        ASSERT_EQ(e.sources.size(), 2u);
        ASSERT_EQ(e.outputs.size(), 3u);
        EXPECT_EQ(e.surfaces[0].name, "upstream");
        EXPECT_EQ(e.surfaces[0].begin, 0u);
        EXPECT_EQ(e.surfaces[0].end, 2u);
        EXPECT_EQ(e.surfaces[1].begin, 2u);
        EXPECT_EQ(e.surfaces[1].end, 4u);
        EXPECT_EQ(e.sources[0].name, "heater A");
        EXPECT_EQ(e.sources[1].name, "heater B");
        EXPECT_EQ(e.outputs[0].name, "off center");
        EXPECT_FALSE(e.outputs[1].point.has_value());
        EXPECT_FALSE(e.outputs[2].point.has_value());
        for (const auto value : e.f)
            EXPECT_NEAR(value, 0, 1e-10);
        for (const auto value : e.output_offset)
            EXPECT_NEAR(value, 0, 1e-10);
        EXPECT_NEAR(e.surfaces[0].maximum, 1e4, 1e-10);
        EXPECT_NEAR(e.surfaces[1].maximum, 9, 1e-10);
        for (double resistance : e.R)
            EXPECT_NEAR(resistance, 0.25, 1e-10);
        EXPECT_NEAR(e.facets[3].area(), 0.5, 1e-10);

        // Reconstruct the three x-cell rows of the basis from the two end
        // surfaces and the Green-Gauss observation at x=1.2.
        core::Matrix<double> v(3, 3);
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_NEAR(e.Vb(0, i), e.Vb(1, i), 1e-10);
            EXPECT_NEAR(e.Vb(2, i), e.Vb(3, i), 1e-10);
            v(0, i) = e.Vb(0, i);
            v(2, i) = e.Vb(2, i);
            v(1, i) = e.L(0, i) - 0.15 * (v(0, i) - v(2, i));
            EXPECT_NEAR(e.L(1, i), v(0, i), 1e-10);
            EXPECT_NEAR(e.L(2, i), v(2, i), 1e-10);
            EXPECT_NEAR(e.B(i, 0), v(0, i), 1e-10);
            EXPECT_NEAR(e.B(i, 1), v(2, i), 1e-10);
        }
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                double k = 0, c = 0;
                for (std::size_t x = 0; x < 3; ++x)
                    c += 4 * v(x, i) * v(x, j);
                for (std::size_t x = 1; x < 3; ++x)
                    k += 2 * (v(x, i) - v(x - 1, i)) * (v(x, j) - v(x - 1, j));
                EXPECT_NEAR(e.K(i, j), k, 1e-10);
                EXPECT_NEAR(e.C(i, j), c, 1e-10);
            }
    }

    void expect_roundtrip(const Erom& before, const Erom& after)
    {
        const auto matrix = [](const auto& a, const auto& b) {
            ASSERT_EQ(a.rows(), b.rows());
            ASSERT_EQ(a.cols(), b.cols());
            for (std::size_t i = 0; i < a.rows(); ++i)
                EXPECT_TRUE(std::ranges::equal(a.row(i), b.row(i)));
        };
        matrix(before.K, after.K);
        matrix(before.C, after.C);
        matrix(before.B, after.B);
        matrix(before.L, after.L);
        matrix(before.Vb, after.Vb);
        EXPECT_EQ(before.f, after.f);
        EXPECT_EQ(before.output_offset, after.output_offset);
        EXPECT_EQ(before.R, after.R);
        EXPECT_EQ(before.extent, after.extent);
        ASSERT_EQ(before.facets.size(), after.facets.size());
        ASSERT_EQ(before.surfaces.size(), after.surfaces.size());
        ASSERT_EQ(before.sources.size(), after.sources.size());
        ASSERT_EQ(before.outputs.size(), after.outputs.size());
        const auto same_facet = [](const Facet& a, const Facet& b) {
            return a.axis == b.axis && a.normal == b.normal && a.coordinate == b.coordinate && a.bounds == b.bounds;
        };
        EXPECT_TRUE(std::ranges::equal(before.facets, after.facets, same_facet));
        for (std::size_t i = 0; i < before.surfaces.size(); ++i) {
            const auto& a = before.surfaces[i];
            const auto& b = after.surfaces[i];
            EXPECT_EQ(a.name, b.name);
            EXPECT_EQ(a.minimum, b.minimum);
            EXPECT_EQ(a.maximum, b.maximum);
            EXPECT_EQ(a.begin, b.begin);
            EXPECT_EQ(a.end, b.end);
        }
        for (std::size_t i = 0; i < before.sources.size(); ++i)
            EXPECT_EQ(before.sources[i].name, after.sources[i].name);
        for (std::size_t i = 0; i < before.outputs.size(); ++i) {
            EXPECT_EQ(before.outputs[i].name, after.outputs[i].name);
            EXPECT_EQ(before.outputs[i].point, after.outputs[i].point);
        }
    }

    Convection convection(double h, double ambient)
    {
        using expression::CompiledExpression;
        return {CompiledExpression::make_constant(h), CompiledExpression::make_constant(ambient)};
    }

    void compare(const Project& mixed, const Project& full, mhs::solver::Study study)
    {
        const auto opts = accurate_options();
        const auto detailed = solver::solve(full, study, {}, opts), reduced = solver::solve(mixed, study, {}, opts);
        ASSERT_TRUE(detailed.converged);
        ASSERT_TRUE(reduced.converged);
        ASSERT_EQ(detailed.snapshot_times, reduced.snapshot_times);
        ASSERT_EQ(reduced.output_traces.size(), 3u);
        EXPECT_EQ(reduced.find_output(0, 0), &reduced.output_traces[0]);

        for (std::size_t i = 0; i < detailed.snapshot_times.size(); ++i) {
            const auto* t = detailed.snapshot_states.data() + i * full.dof_count();
            EXPECT_NEAR(reduced.output_traces[0].values[i], detailed.output_traces[0].values[i], 1e-4);
            EXPECT_NEAR(reduced.output_traces[1].values[i], (t[0] + t[1]) / 2, 1e-4);
            EXPECT_NEAR(reduced.output_traces[2].values[i], (t[4] + t[5]) / 2, 1e-4);
            if (i == 0 && study.type == mhs::solver::StudyType::Transient) {
                EXPECT_NEAR(reduced.output_traces[0].values[i], study.initial_temperature, 1e-10);
            }
        }
        const auto& t = detailed.state;
        EXPECT_GT(std::abs(detailed.output_traces[0].values.back() - (t[2] + t[3]) / 2), 0.01);
        EXPECT_NEAR(reduced.state.back(), detailed.state.back(), 1e-4);
    }
} // namespace

TEST(EromTest, ExtractRoundTripAndEmbed)
{
    const auto definition = fixture();
    const auto result = extract(definition, mesh, ranges, tolerance);
    EXPECT_LE(result.statistics.output_error, tolerance);
    ASSERT_NO_FATAL_FAILURE(expect_asset(result.asset));

    const auto path = xml_path();
    write_erom(path, result.asset);
    const auto e = io::read_erom(path);
    std::filesystem::remove(path);
    ASSERT_NO_FATAL_FAILURE(expect_roundtrip(result.asset, *e));
    auto fom = std::make_shared<const Fom>(compiler::compile_fom(definition, mesh));

    FomDefinition sink;
    sink.materials.push_back(definition.materials[0]);
    sink.volumes = {{0, core::invalid_id, {{GeometryOperation::Add, {}, {1, 1, 1}}}}};
    sink.thermal_boundaries = {{{{Axis::X, 1, {0, 1, 0, 1}}}, DirichletBoundary {"288"}}};
    auto body = std::make_shared<const Fom>(compiler::compile_fom(sink, {{0, 1}, {0, 1}, {0, 1}}));
    ComponentInstance external {{3, 0, 0}, body, {}, {}};
    ComponentInstance package {
        {}, e, {[](double) { return 5.; }, [](double) { return 8.; }}, {convection(3, 299), convection(4, 302)}};
    const auto mixed = mhs::compiler::compile_project({{package, external}, {}});
    const auto full = mhs::compiler::compile_project({{{{}, fom, {}, {}}, external}, {}});
    ASSERT_EQ(mixed.dof_count(), 4u);
    ASSERT_EQ(full.dof_count(), 7u);
    ASSERT_EQ(mixed.contacts().size(), 2u);
    compare(mixed, full, {});
    compare(mixed, full, {mhs::solver::StudyType::Transient, 304, 4, 0.5});
}

TEST(EromTest, PassiveCooling)
{
    auto definition = fixture();
    definition.sources.clear();
    for (auto& volume : definition.volumes)
        volume.source = core::invalid_id;
    definition.point_probes.clear();
    const auto result = extract(definition, mesh, ranges, tolerance);
    EXPECT_LE(result.statistics.output_error, tolerance);
    const auto path = xml_path();
    write_erom(path, result.asset);
    const auto passive = io::read_erom(path);
    std::filesystem::remove(path);
    ASSERT_NO_FATAL_FAILURE(expect_roundtrip(result.asset, *passive));
    EXPECT_TRUE(passive->sources.empty());
    EXPECT_TRUE(passive->outputs.empty());
    EXPECT_EQ(passive->B.cols(), 0u);
    EXPECT_EQ(passive->L.rows(), 0u);

    const BoundaryOverrides cooling {convection(3, 300), convection(4, 300)};
    const auto reduced = compiler::compile_project({{{{}, passive, {}, cooling}}, {}});
    const auto fom = std::make_shared<const Fom>(compiler::compile_fom(definition, mesh));
    const auto full = compiler::compile_project({{{{}, fom, {}, cooling}}, {}});
    const auto steady = compiler::compile_project({{{{}, passive, {}, {convection(3, 299), convection(4, 302)}}}, {}});
    EXPECT_TRUE(solver::solve(steady).converged);

    const auto opts = accurate_options();
    const solver::Study study {solver::StudyType::Transient, 330, 1, 0.125};
    const auto a = solver::solve(full, study, {}, opts), b = solver::solve(reduced, study, {}, opts);
    ASSERT_TRUE(a.converged);
    ASSERT_TRUE(b.converged);
    ASSERT_EQ(a.snapshot_times, b.snapshot_times);
    for (std::size_t i = 0; i < a.snapshot_times.size(); ++i)
        for (FacetId id = 0; id < passive->facets.size(); ++id) {
            const auto row = passive->Vb.row(id);
            const auto* state = b.snapshot_states.data() + i * reduced.dof_count();
            const auto& facet = passive->facets[id];
            const auto match = std::ranges::find_if(fom->mesh.exterior_facets, [&](const auto& face) {
                const auto& f = face.geometry;
                return f.axis == facet.axis && f.normal == facet.normal && f.coordinate == facet.coordinate
                    && f.bounds == facet.bounds;
            });
            ASSERT_TRUE(match != fom->mesh.exterior_facets.end());
            EXPECT_NEAR(std::inner_product(row.begin(), row.end(), state, 0.0),
                a.snapshot_states[i * full.dof_count() + match->owner], 1e-4);
        }
}

TEST(EromTest, FreezeMaterialAndBoundaryLaws)
{
    FomDefinition definition;
    definition.reference_temperature = 295;
    definition.materials
        = {{"solid", {MaterialKind::Solid, "2+x+0.01*T+t", "3+0.005*T+t", "3+0.005*T+t", "1+0.001*T+t", "4+y+t", {}}}};
    // A zero-density explicit channel spans both blocks.
    definition.sources = {{"shared heater", "0"}};
    definition.volumes = {{0, 0, {{GeometryOperation::Add, {2, 1, 0}, {3, 2, 1}}}},
        {0, 0, {{GeometryOperation::Add, {3, 1, 0}, {4, 2, 1}}}}};
    definition.thermal_boundaries
        = {{{{Axis::X, 4, {1, 2, 0, 1}}}, ConvectionBoundary {"2+0.01*T+y+t", "T+5+z+t"}, "BCI"},
            {{{Axis::X, 2, {1, 2, 0, 1}}}, DirichletBoundary {"T+10+t"}, "fixed temperature"},
            {{{Axis::Y, 1, {2, 4, 0, 1}}}, NeumannBoundary {"1+0.01*T+z+t"}, "fixed flux"},
            {{{Axis::Z, 0, {2, 4, 1, 2}}}, ConvectionBoundary {"1+0.01*T+x+t", "T-3+t"}, "fixed HTC"}};
    definition.default_thermal_boundary = ConvectionBoundary {"1+y", "T+7+t"};
    definition.point_probes
        = {{"fixed trace", 2, 1.5, 0.5}, {"interior", 2.7, 1.5, 0.5}, {"BCI cell center", 3.5, 1.5, 0.5}};
    const MeshSpec grid {{2, 3, 4}, {1, 2}, {0, 1}};
    const auto result = extract(definition, grid, {{0, {1, 20}}}, tolerance);
    EXPECT_LE(result.statistics.output_error, tolerance);
    const auto& asset = result.asset;
    ASSERT_EQ(asset.sources.size(), 1u);
    ASSERT_EQ(asset.outputs.size(), 4u);
    EXPECT_NEAR(asset.output_offset[0], 305, 1e-10);
    EXPECT_EQ(asset.extent, (Vec3 {2, 1, 1}));
    EXPECT_NEAR(asset.facets.at(0).coordinate, 2, 1e-10);
    EXPECT_EQ(asset.outputs[0].point, (Vec3 {0, 0.5, 0.5}));
    ASSERT_TRUE(std::ranges::any_of(asset.f, [](double v) { return v != 0; })) << "fixed load was lost";
    const auto path = xml_path();
    write_erom(path, asset);
    const auto rom = io::read_erom(path);
    std::filesystem::remove(path);
    ASSERT_NO_FATAL_FAILURE(expect_roundtrip(asset, *rom));

    // Independently specify the linear FOM frozen at (T=295, t=0).
    auto frozen = definition;
    frozen.materials[0].value = {MaterialKind::Solid, "2+x+2.95", "4.475", "4.475", "1.295", "4+y", {}};
    frozen.thermal_boundaries[0].condition = ConvectionBoundary {"4.95+y", "300+z"};
    frozen.thermal_boundaries[1].condition = DirichletBoundary {"305"};
    frozen.thermal_boundaries[2].condition = NeumannBoundary {"3.95+z"};
    frozen.thermal_boundaries[3].condition = ConvectionBoundary {"3.95+x", "292"};
    frozen.default_thermal_boundary = ConvectionBoundary {"1+y", "302"};

    for (double power : {0.0, 3.0}) {
        frozen.sources[0].density = power == 0 ? "0" : "1.5";
        auto fom = std::make_shared<const Fom>(compiler::compile_fom(frozen, grid));
        ComponentInstance package {{2, 1, 0}, rom, {}, {convection(6.45, 300.5)}};
        if (power != 0)
            package.powers = {[power](double) { return power; }};
        const auto full = compiler::compile_project({{{{}, fom, {}, {}}}, {}});
        const auto reduced = compiler::compile_project({{package}, {}});
        for (auto study : {solver::Study {}, solver::Study {solver::StudyType::Transient, 304, 1, 0.25}}) {
            const auto opts = accurate_options();
            const auto a = solver::solve(full, study, {}, opts), b = solver::solve(reduced, study, {}, opts);
            ASSERT_TRUE(a.converged);
            ASSERT_TRUE(b.converged);
            ASSERT_EQ(a.snapshot_times, b.snapshot_times);
            for (std::size_t i = 0; i < a.snapshot_times.size(); ++i) {
                for (std::size_t j = 0; j < 3; ++j)
                    EXPECT_NEAR(a.output_traces[j].values[i], b.output_traces[j].values[i], 1e-4);
                EXPECT_NEAR(
                    (a.snapshot_states[i * 2] + a.snapshot_states[i * 2 + 1]) / 2, b.output_traces[3].values[i], 1e-4);
            }
        }
    }
}

TEST(EromTest, RejectsReplaceableBoundaryProbe)
{
    auto definition = fixture();
    definition.point_probes.push_back({"HTC trace", 3, 0.5, 0.5});
    EXPECT_THROW(extract(definition, mesh, ranges, tolerance), std::invalid_argument);
}

TEST(EromTest, RejectsNonConvectionGroup)
{
    auto definition = fixture();
    definition.thermal_boundaries.push_back({{}, NeumannBoundary {}});
    auto selected = ranges;
    selected.emplace(2, HtcRange {1, 10});
    EXPECT_THROW(extract(definition, mesh, selected, tolerance), std::invalid_argument);
}

TEST(EromTest, RejectsLegacyXmlVersion)
{
    const auto path = xml_path();
    {
        std::ofstream invalid(path);
        invalid << "<Erom version=\"2\"/>";
    }
    EXPECT_THROW(io::read_erom(path), std::invalid_argument);
    std::filesystem::remove(path);
}
