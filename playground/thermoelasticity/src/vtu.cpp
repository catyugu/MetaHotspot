#include "model.hpp"
#include <span>

#include <fstream>
#include <iomanip>

namespace thermo {
    template <int P> void write_vtu(const std::string& path, const Model& model, const Result<P>& r)
    {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path);
        out << std::setprecision(17);
        const auto cells = r.elements.size();
        // VTK corners, edges, faces and center mapped to x-fastest tensor order.
        constexpr int quadratic[]
            = {0, 2, 8, 6, 18, 20, 26, 24, 1, 5, 7, 3, 19, 23, 25, 21, 9, 11, 17, 15, 12, 14, 10, 16, 4, 22, 13};
        constexpr int linear[] = {0, 1, 3, 2, 4, 5, 7, 6};
        const std::span<const int> order = P == 1 ? std::span<const int>(linear) : std::span<const int>(quadratic);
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
            << "<UnstructuredGrid><Piece NumberOfPoints=\"" << order.size() * cells << "\" NumberOfCells=\"" << cells
            << "\">\n"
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
        for (size_t i = 0; i < order.size() * cells; ++i)
            out << i << ' ';
        out << "</DataArray>\n";
        array("offsets", 1, "Int64");
        for (size_t i = 1; i <= cells; ++i)
            out << order.size() * i << ' ';
        out << "</DataArray>\n";
        array("types", 1, "UInt8");
        for (size_t i = 0; i < cells; ++i)
            out << (P == 1 ? "12 " : "29 ");
        out << "</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>\n";
        out.close();
    }
    template void write_vtu<1>(const std::string&, const Model&, const Result<1>&);
    template void write_vtu<2>(const std::string&, const Model&, const Result<2>&);
} // namespace thermo
