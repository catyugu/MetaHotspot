#include "thermo.hpp"

#include <fstream>
#include <iomanip>

namespace thermo {
    void write_vtu(const std::string& path, const Model& model, const Result& r)
    {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path);
        out << std::setprecision(17);
        const auto cells = r.elements.size();
        // VTK corners, edges, faces and center mapped to x-fastest tensor order.
        constexpr int order[]
            = {0, 2, 8, 6, 18, 20, 26, 24, 1, 5, 7, 3, 19, 23, 25, 21, 9, 11, 17, 15, 12, 14, 10, 16, 4, 22, 13};
        auto array = [&](const char* name, int components, const char* type = "Float64") {
            out << "<DataArray Name=\"" << name << "\" NumberOfComponents=\"" << components << "\" type=\"" << type
                << "\" format=\"ascii\">\n";
        };
        auto vectors = [&](const char* name, const std::vector<Vec>& field) {
            array(name, 3);
            for (const auto& e : r.elements)
                for (int a : order) {
                    auto [x, y, z] = field[e.nodes[a]];
                    out << x << ' ' << y << ' ' << z << '\n';
                }
            out << "</DataArray>\n";
        };
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">"
            << "<UnstructuredGrid><Piece NumberOfPoints=\"" << 27 * cells << "\" NumberOfCells=\"" << cells << "\">\n"
            << "<PointData Scalars=\"Temperature\" Vectors=\"Displacement\" Tensors=\"Stress\">\n";
        array("Temperature", 1);
        for (const auto& e : r.elements)
            for (int a : order)
                out << r.temperature[e.nodes[a]] << '\n';
        out << "</DataArray>\n";
        vectors("Displacement", r.displacement);
        array("Stress", 9);
        for (const auto& e : r.elements) {
            auto s = stress(model, r, e);
            for (int a : order) {
                for (int j : {0, 5, 4, 5, 1, 3, 4, 3, 2})
                    out << s[a][j] << ' ';
                out << '\n';
            }
        }
        out << "</DataArray></PointData><Points>\n";
        vectors("Points", r.points);
        out << "</Points><Cells>\n";
        array("connectivity", 1, "Int64");
        for (size_t i = 0; i < 27 * cells; ++i)
            out << i << ' ';
        out << "</DataArray>\n";
        array("offsets", 1, "Int64");
        for (size_t i = 1; i <= cells; ++i)
            out << 27 * i << ' ';
        out << "</DataArray>\n";
        array("types", 1, "UInt8");
        for (size_t i = 0; i < cells; ++i)
            out << "29 ";
        out << "</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>\n";
        out.close();
    }
} // namespace thermo
