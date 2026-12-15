#include "pta/io.hpp"
#include "pta_test_utils.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace {
    // Two layers sharing one 2 x 2 grid: the second layer must be selected by
    // MaterialMapLayerIndex, not by the PTA layer position.
    const std::string two_layer_map
        = R"json({"format":"rdleq.materialmap.v1","units":{"length":"mm","thermal_conductivity":"W/(m*K)","density":"kg/m3","specific_heat":"J/(kg*K)"},"properties":["kx","ky","kz","density","specific_heat"],"grid":{"bounds_mm":{"x":[0.0,4.0],"y":[0.0,2.0]},"counts":{"x":2,"y":2}},"layers":[{"name":"RDL1","thickness_mm":0.008,"values":[[1.0,1.0,1.0,1000.0,500.0],[2.0,2.0,2.0,2000.0,600.0],[3.0,3.0,3.0,3000.0,700.0],[4.0,4.0,4.0,4000.0,800.0]]},{"name":"Via","thickness_mm":0.004,"values":[[10.0,11.0,12.0,1100.0,510.0],[20.0,21.0,22.0,2200.0,620.0],[30.0,31.0,32.0,3300.0,730.0],[40.0,41.0,42.0,4400.0,840.0]]}]})json";

    std::string structure(const std::string& layers, const std::string& maps,
        const std::string& z_axis = "<arr:double>0</arr:double><arr:double>0.008</arr:double>",
        const std::string& x_axis = "<arr:double>0</arr:double><arr:double>2</arr:double><arr:double>4</arr:double>",
        const std::string& y_axis = "<arr:double>0</arr:double><arr:double>1</arr:double><arr:double>2</arr:double>")
    {
        return R"(<?xml version="1.0" encoding="utf-8"?>
<Structure>
    <StudyType>Steady</StudyType>
    <LengthUnit>Mm</LengthUnit>
    <InitialTemperature>300</InitialTemperature>
    <OtherThermalBondary i:type="a:SecondTypeThermalBoundary"><a:HeatFlux>0</a:HeatFlux></OtherThermalBondary>
    <GeneratedMesh>
        <g:XArray>)"
            + x_axis + R"(</g:XArray>
        <g:YArray>)"
            + y_axis + R"(</g:YArray>
        <g:ZArray>)"
            + z_axis + R"(</g:ZArray>
    </GeneratedMesh>
    <Materials>
        <arr:KeyValueOfstringMaterialGyu7GfTz>
            <arr:Key>solid</arr:Key>
            <arr:Value>
                <Density>1000</Density>
                <FluidMaterial>false</FluidMaterial>
                <SpecificHeatCapacity>500</SpecificHeatCapacity>
                <ThermalConductivity>9,9,9</ThermalConductivity>
            </arr:Value>
        </arr:KeyValueOfstringMaterialGyu7GfTz>
    </Materials>
    <Layers>)"
            + layers + R"(</Layers>)" + maps + "\n</Structure>\n";
    }

    std::string map_layer(const std::string& id, const std::string& index, const std::string& width = "4",
        const std::string& height = "2", const std::string& x_offset = "0", const std::string& y_offset = "0")
    {
        const std::string id_element = id.empty() ? "" : "<MaterialMapId>" + id + "</MaterialMapId>";
        return R"(<Layer>
            <Blocks><Block>
                <AllRects><Rect>
                    <Add_sub>true</Add_sub>
                    <XExpression>0</XExpression>
                    <YExpression>0</YExpression>
                    <WidthExpression>)"
            + width + R"(</WidthExpression>
                    <HeightExpression>)"
            + height + R"(</HeightExpression>
                </Rect></AllRects>
                <MaterialName />
                <Name>RDL1</Name>
                <ThicknessExpression>0.008</ThicknessExpression>
                <XOffsetExpression>0</XOffsetExpression>
                <YOffsetExpression>0</YOffsetExpression>
            </Block></Blocks>
            <IsMaterialMapLayer>true</IsMaterialMapLayer>)"
            + id_element + "<MaterialMapLayerIndex>" + index + R"(</MaterialMapLayerIndex>
            <Name>RDL1</Name>
            <ThicknessExpression>0.008</ThicknessExpression>
            <XOffsetExpression>)"
            + x_offset + R"(</XOffsetExpression>
            <YOffsetExpression>)"
            + y_offset + R"(</YOffsetExpression>
        </Layer>)";
    }

    std::string ordinary_layer(const std::string& material, const std::string& thickness)
    {
        return R"(<Layer>
            <Blocks><Block>
                <AllRects><Rect>
                    <Add_sub>true</Add_sub>
                    <XExpression>0</XExpression>
                    <YExpression>0</YExpression>
                    <WidthExpression>4</WidthExpression>
                    <HeightExpression>2</HeightExpression>
                </Rect></AllRects>
                <MaterialName>)"
            + material + R"(</MaterialName>
                <Name>cover</Name>
                <ThicknessExpression>)"
            + thickness + R"(</ThicknessExpression>
                <XOffsetExpression>0</XOffsetExpression>
                <YOffsetExpression>0</YOffsetExpression>
            </Block></Blocks>
            <Name>cover</Name>
            <ThicknessExpression>)"
            + thickness + R"(</ThicknessExpression>
            <XOffsetExpression>0</XOffsetExpression>
            <YOffsetExpression>0</YOffsetExpression>
        </Layer>)";
    }

    std::string material_maps(const std::string& id, const std::string& json)
    {
        return "<MaterialMaps><MaterialMapEntry><Content>" + json + "</Content><Id>" + id
            + "</Id></MaterialMapEntry></MaterialMaps>";
    }

    std::filesystem::path test_dir()
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        auto dir = std::filesystem::current_path() / "mhs_test_material_map" / info->name();
        std::filesystem::create_directories(dir);
        return dir;
    }

    std::string write_xml(const std::string& contents)
    {
        const auto path = test_dir() / "input.xml";
        std::ofstream out(path);
        out << contents;
        return path.string();
    }

    mhs::app::pta::Input read(const std::string& contents)
    {
        const auto path = write_xml(contents);
        struct Guard {
            std::filesystem::path path;
            ~Guard()
            {
                std::error_code ignored;
                std::filesystem::remove(path, ignored);
            }
        } guard {path};
        return mhs::app::pta::read_xml(path);
    }

    mhs::model::CellId cell_at(const mhs::model::Fom& model, double x, double y, double z)
    {
        for (mhs::model::CellId cell = 0; cell < model.mesh.cell_count(); ++cell) {
            const auto center = model.mesh.cell(cell).center();
            if (std::abs(center[0] - x) < 1e-12 && std::abs(center[1] - y) < 1e-12 && std::abs(center[2] - z) < 1e-12)
                return cell;
        }
        throw std::runtime_error("cell not found");
    }

    std::array<double, 5> cell_values(const mhs::model::Fom& model, mhs::model::CellId cell)
    {
        const auto center = model.mesh.cell(cell).center();
        const auto& props = model.material_table[model.cell_material[cell]];
        const mhs::expression::FieldContext context {center[0], center[1], center[2], 300.0, 0.0};
        return {props.kx.eval(context), props.ky.eval(context), props.kz.eval(context), props.rho.eval(context),
            props.c.eval(context)};
    }

    void expect_values(const std::array<double, 5>& actual, const std::array<double, 5>& expected)
    {
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_DOUBLE_EQ(actual[i], expected[i]) << "column " << i;
    }
} // namespace

TEST(MaterialMapTest, ImportedLayerCellsTakeMapProperties)
{
    auto input = read(structure(map_layer("map-1", "0"), material_maps("map-1", two_layer_map)));
    ASSERT_TRUE(input.material_maps.has_value());
    ASSERT_EQ(input.material_maps->maps.size(), 1u);
    EXPECT_EQ(input.material_maps->maps[0].columns, 2u);
    EXPECT_EQ(input.material_maps->maps[0].rows, 2u);
    ASSERT_EQ(input.material_maps->maps[0].layers.size(), 2u);
    EXPECT_EQ(input.model.volumes.size(), 1u);
    EXPECT_EQ(input.model.volumes[0].source, mhs::core::invalid_id);
    EXPECT_TRUE(input.model.sources.empty());

    const auto model = test_pta::compile_fom(input);
    ASSERT_EQ(model.mesh.cell_count(), 4u);
    EXPECT_TRUE(model.source_terms.empty());
    constexpr double mm = 1e-3;
    expect_values(cell_values(model, cell_at(model, 1 * mm, 0.5 * mm, 0.004 * mm)), {1.0, 1.0, 1.0, 1000.0, 500.0});
    expect_values(cell_values(model, cell_at(model, 1 * mm, 1.5 * mm, 0.004 * mm)), {3.0, 3.0, 3.0, 3000.0, 700.0});
    expect_values(cell_values(model, cell_at(model, 3 * mm, 0.5 * mm, 0.004 * mm)), {2.0, 2.0, 2.0, 2000.0, 600.0});
    expect_values(cell_values(model, cell_at(model, 3 * mm, 1.5 * mm, 0.004 * mm)), {4.0, 4.0, 4.0, 4000.0, 800.0});
}

TEST(MaterialMapTest, ImportedLayerSelectsTheReferencedMapLayer)
{
    auto input = read(structure(map_layer("map-1", "1"), material_maps("map-1", two_layer_map)));
    const auto model = test_pta::compile_fom(input);
    constexpr double mm = 1e-3;
    expect_values(cell_values(model, cell_at(model, 1 * mm, 0.5 * mm, 0.004 * mm)), {10.0, 11.0, 12.0, 1100.0, 510.0});
    expect_values(cell_values(model, cell_at(model, 3 * mm, 1.5 * mm, 0.004 * mm)), {40.0, 41.0, 42.0, 4400.0, 840.0});
}

TEST(MaterialMapTest, ImportedLayerMapsThroughItsXYOffset)
{
    const std::string x_axis = "<arr:double>10</arr:double><arr:double>12</arr:double><arr:double>14</arr:double>";
    const std::string y_axis = "<arr:double>-5</arr:double><arr:double>-4</arr:double><arr:double>-3</arr:double>";
    auto input = read(structure(map_layer("map-1", "0", "4", "2", "10", "-5"), material_maps("map-1", two_layer_map),
        "<arr:double>0</arr:double><arr:double>0.008</arr:double>", x_axis, y_axis));
    const auto model = test_pta::compile_fom(input);
    constexpr double mm = 1e-3;
    expect_values(cell_values(model, cell_at(model, 11 * mm, -4.5 * mm, 0.004 * mm)), {1.0, 1.0, 1.0, 1000.0, 500.0});
    expect_values(cell_values(model, cell_at(model, 13 * mm, -3.5 * mm, 0.004 * mm)), {4.0, 4.0, 4.0, 4000.0, 800.0});
}

TEST(MaterialMapTest, ImportedLayerMapsSubdividedCells)
{
    const std::string x_axis = "<arr:double>0</arr:double><arr:double>1</arr:double><arr:double>2</arr:double>"
                               "<arr:double>3</arr:double><arr:double>4</arr:double>";
    const std::string y_axis = "<arr:double>0</arr:double><arr:double>0.5</arr:double><arr:double>1</arr:double>"
                               "<arr:double>1.5</arr:double><arr:double>2</arr:double>";
    auto input = read(structure(map_layer("map-1", "0"), material_maps("map-1", two_layer_map),
        "<arr:double>0</arr:double><arr:double>0.008</arr:double>", x_axis, y_axis));
    const auto model = test_pta::compile_fom(input);
    ASSERT_EQ(model.mesh.cell_count(), 16u);
    constexpr double mm = 1e-3;
    // One MaterialMap cell covers several solve cells; the cell center picks it.
    expect_values(cell_values(model, cell_at(model, 1.5 * mm, 0.25 * mm, 0.004 * mm)), {1.0, 1.0, 1.0, 1000.0, 500.0});
    expect_values(cell_values(model, cell_at(model, 2.5 * mm, 0.25 * mm, 0.004 * mm)), {2.0, 2.0, 2.0, 2000.0, 600.0});
    expect_values(cell_values(model, cell_at(model, 0.5 * mm, 1.75 * mm, 0.004 * mm)), {3.0, 3.0, 3.0, 3000.0, 700.0});
    expect_values(cell_values(model, cell_at(model, 3.5 * mm, 1.75 * mm, 0.004 * mm)), {4.0, 4.0, 4.0, 4000.0, 800.0});
}

TEST(MaterialMapTest, ImportedLayerUsesMillimetreMapBoundsInAnyLengthUnit)
{
    std::string xml = structure(map_layer("map-1", "0", "0.004", "0.002"), material_maps("map-1", two_layer_map),
        "<arr:double>0</arr:double><arr:double>0.000008</arr:double>",
        "<arr:double>0</arr:double><arr:double>0.002</arr:double><arr:double>0.004</arr:double>",
        "<arr:double>0</arr:double><arr:double>0.001</arr:double><arr:double>0.002</arr:double>");
    const std::string millimetre_unit = "<LengthUnit>Mm</LengthUnit>";
    xml.replace(xml.find(millimetre_unit), millimetre_unit.size(), "<LengthUnit>M</LengthUnit>");
    const auto model = test_pta::compile_fom(read(xml));
    constexpr double mm = 1e-3;
    expect_values(cell_values(model, cell_at(model, 1 * mm, 0.5 * mm, 0.004 * mm)), {1.0, 1.0, 1.0, 1000.0, 500.0});
    expect_values(cell_values(model, cell_at(model, 3 * mm, 1.5 * mm, 0.004 * mm)), {4.0, 4.0, 4.0, 4000.0, 800.0});
}

TEST(MaterialMapTest, ImportedLayerKeepsOrdinaryLayers)
{
    const std::string z_axis = "<arr:double>0</arr:double><arr:double>0.008</arr:double><arr:double>0.028</arr:double>";
    auto input = read(structure(
        ordinary_layer("solid", "0.02") + map_layer("map-1", "0"), material_maps("map-1", two_layer_map), z_axis));
    const auto model = test_pta::compile_fom(input);
    ASSERT_EQ(model.mesh.cell_count(), 8u);
    constexpr double mm = 1e-3;
    expect_values(cell_values(model, cell_at(model, 1 * mm, 0.5 * mm, 0.004 * mm)), {1.0, 1.0, 1.0, 1000.0, 500.0});
    expect_values(cell_values(model, cell_at(model, 1 * mm, 0.5 * mm, 0.018 * mm)), {9.0, 9.0, 9.0, 1000.0, 500.0});
    EXPECT_EQ(model.source_terms.size(), 4u);
}

TEST(MaterialMapTest, ImportedLayerRequiresMapId)
{
    EXPECT_THROW(read(structure(map_layer("", "0"), material_maps("map-1", two_layer_map))), std::runtime_error);
}

TEST(MaterialMapTest, ImportedLayerRejectsUnknownMapId)
{
    EXPECT_THROW(
        read(structure(map_layer("missing", "0"), material_maps("map-1", two_layer_map))), std::invalid_argument);
}

TEST(MaterialMapTest, ImportedLayerRejectsOutOfRangeLayerIndex)
{
    EXPECT_THROW(read(structure(map_layer("map-1", "2"), material_maps("map-1", two_layer_map))), std::out_of_range);
}

TEST(MaterialMapTest, ImportedLayerRejectsMismatchedRectangle)
{
    EXPECT_THROW(
        read(structure(map_layer("map-1", "0", "3"), material_maps("map-1", two_layer_map))), std::invalid_argument);
}

TEST(MaterialMapTest, ImportedLayerRejectsMissingMaterialMaps)
{
    EXPECT_THROW(read(structure(map_layer("map-1", "0"), "")), std::invalid_argument);
}

TEST(MaterialMapTest, ImportedLayerRejectsMalformedCellTuple)
{
    auto json = two_layer_map;
    const std::string complete = "[10.0,11.0,12.0,1100.0,510.0]";
    json.replace(json.find(complete), complete.size(), "[10.0,11.0,12.0,1100.0]");
    EXPECT_THROW(read(structure(map_layer("map-1", "0"), material_maps("map-1", json))), std::invalid_argument);
}
