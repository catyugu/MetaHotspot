#include "cases/package.hpp"
#include "cases/plate.hpp"
#include "report.hpp"
#include <charconv>
#include <string_view>

namespace {
    using namespace examples;
    using namespace std;
    constexpr auto usage = "thermoelasticity plate|package [--order 1|2] [--size 10K|100K|500K|1M|2M|4M|10M] [--nx N "
                           "--ny N --nz N | --x X --y Y --z Z] [--refine N] [--tol T] [--vtu PATH] [--json]";

    Vec preset(bool package, int order, string_view size)
    {
        constexpr string_view sizes[] = {"10K", "100K", "500K", "1M", "2M", "4M", "10M"};
        // In-plane and through-thickness densities. Q2 retains the original four large meshes.
        constexpr double table[2][2][7][2] = {
            {{{3.62, 3.62}, {7.88, 9.03}, {15.14, 14.99}, {19.08, 18.89}, {23.56, 23.56}, {30.89, 28.77},
                 {41.1, 40.69}},
                {{1.75, 1.75}, {4.34, 4.34}, {8.1, 6.97}, {9.08, 9.08}, {11.7, 11.7}, {15.43, 14.8}, {20.6, 20.6}}},
            {{{2.14, 2.14}, {5.41, 4.98}, {8.52, 9.25}, {11.66, 10.97}, {14.84, 14.84}, {19.24, 18.69}, {25.62, 25.62}},
                {{.68, .68}, {2.41, 3}, {4.35, 5.04}, {5.7, 5.7}, {7.55, 6.9}, {9.3, 9.3}, {12.8, 12.8}}}};
        auto i = find(begin(sizes), end(sizes), size);
        if (i == end(sizes))
            throw invalid_argument(usage);
        auto [xy, z] = table[package][order - 1][i - begin(sizes)];
        return {xy, xy, z};
    }

    template <class T> T number(string_view s)
    {
        T value {};
        auto [p, ec] = from_chars(s.data(), s.data() + s.size(), value);
        if (ec != errc {} || p != s.data() + s.size() || !(value > 0) || !isfinite(value))
            throw invalid_argument("Expected a positive number");
        return value;
    }
}
int main(int argc, char** argv)
try {
    if (argc < 2)
        throw invalid_argument(usage);
    string name = argv[1], size = "1M", vtu;
    if (name == "--help") {
        cout << usage << '\n';
        return 0;
    }
    if (name != "plate" && name != "package")
        throw invalid_argument(usage);
    int order = 2;
    double tol = default_tolerance;
    bool json = false;
    Mesh mesh {};
    for (int i = 2; i < argc; ++i) {
        string opt = argv[i];
        if (opt == "--json") {
            json = true;
            continue;
        }
        if (++i == argc)
            throw invalid_argument(usage);
        string value = argv[i];
        if (opt == "--size")
            size = value;
        else if (opt == "--order")
            order = number<int>(value);
        else if (opt == "--refine")
            mesh.refine = number<int>(value);
        else if (opt == "--tol")
            tol = number<double>(value);
        else if (opt == "--vtu")
            vtu = value;
        else if (opt == "--nx" || opt == "--ny" || opt == "--nz")
            mesh.counts[opt.back() - 'x'] = number<int>(value);
        else if (opt == "--x" || opt == "--y" || opt == "--z")
            mesh.density[opt.back() - 'x'] = number<double>(value);
        else
            throw invalid_argument(usage);
    }
    if (order > 2 || tol >= 1)
        throw invalid_argument(usage);
    auto defaults = preset(name == "package", order, size);
    for (int d = 0; d < 3; ++d) {
        if (mesh.counts[d] && mesh.density[d])
            throw invalid_argument("Conflicting grid options for one axis");
        if (!mesh.density[d])
            mesh.density[d] = defaults[d];
    }
    auto model = name == "plate" ? plate(mesh) : package(mesh);
    auto run = [&]<int P>() {
        auto result = solve<P>(model, tol);
        if (!vtu.empty())
            write_vtu(vtu, model, result);
        report(name, model, result, tol, json);
    };
    if (order == 1)
        run.operator()<1>();
    else
        run.operator()<2>();
}
catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
