#include "models.hpp"
#include <iostream>

using namespace examples;

int main(int argc, char** argv)
try {
    if (argc > 3)
        throw std::invalid_argument("Usage: examples [plate|package [coarse|mid|fine|finer]]");
    std::string level = argc == 3 ? argv[2] : "coarse";
    auto run = [&](const std::string& name) {
        auto model = make_case(name, level);
        auto r = solve(model, 1e-9);
        auto path = name + "-" + level + ".vtu";
        write_vtu(path, model, r);
        std::cout << path << "  cells=" << r.elements.size() << "  free_dofs=" << r.free_dofs
                  << "  PCG=" << r.iterations << "  residual=" << r.residual << "  warpage_um=" << warpage(model, r)
                  << '\n';
    };
    if (argc == 1)
        for (auto name : {"plate", "package"})
            run(name);
    else
        run(argv[1]);
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
