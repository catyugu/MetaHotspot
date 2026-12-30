#include "report.hpp"
#include <iostream>

using namespace examples;

int main(int argc, char** argv)
try {
    Options options(argc, argv);
    if (options.args.empty() || options.args.size() > 2)
        throw std::invalid_argument("Usage: examples plate|package [coarse|mid|fine|finer] [--tol value]");
    std::string level = options.args.size() == 2 ? options.args[1] : "coarse";
    const auto& name = options.args[0];
    auto model = make_case(name, level);
    auto r = solve(model, options.tolerance);
    auto path = name + "-" + level + ".vtu";
    write_vtu(path, model, r);
    report(name, level, options, model, r);
    std::cout << "VTU  " << path << '\n';
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
