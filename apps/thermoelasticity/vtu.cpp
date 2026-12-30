#include "thermo.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>

namespace thermo {
    void write_vtu(const std::string& path, const Model& model, const Result& r, double time)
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
            << "<UnstructuredGrid><FieldData>\n";
        out << "<DataArray Name=\"TimeValue\" type=\"Float64\" NumberOfTuples=\"1\" format=\"ascii\">";
        out << time << "</DataArray></FieldData><Piece NumberOfPoints=\"" << 27 * cells << "\" NumberOfCells=\""
            << cells << "\">\n"
            << "<PointData Scalars=\"VonMises\" Vectors=\"Displacement\">\n";
        vectors("Displacement", r.displacement);
        array("VonMises", 1);
        for (const auto& e : r.elements) {
            auto s = stress(model, r, e);
            for (int a : order) {
                auto [x, y, z, yz, xz, xy] = s[a];
                double vm = std::sqrt(0.5 * ((x - y) * (x - y) + (y - z) * (y - z) + (z - x) * (z - x))
                    + 3 * (yz * yz + xz * xz + xy * xy));
                if (!std::isfinite(vm))
                    throw std::runtime_error("Nonfinite von Mises stress");
                out << vm << '\n';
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
