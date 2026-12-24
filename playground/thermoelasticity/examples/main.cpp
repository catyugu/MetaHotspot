#include "models.hpp"
#include <iostream>

using namespace examples;

int main(int argc, char** argv)
try {
    auto run = [](const std::string& name) {
        auto model = make_case(name, name == "plate" ? 13 : 6);
        auto r = solve(model, 1e-9);
        write_vtu(name + ".vtu", model, r);
        std::cout << name << ".vtu  cells=" << r.elements.size() << "  free_dofs=" << r.free_dofs
                  << "  PCG=" << r.iterations << "  residual=" << r.residual << "  warpage_um=" << warpage(model, r)
                  << '\n';
    };
    if (argc == 1)
        for (auto name : {"plate", "package"})
            run(name);
    for (int i = 1; i < argc; ++i)
        run(argv[i]);
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
