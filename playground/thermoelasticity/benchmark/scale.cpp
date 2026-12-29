#include "../examples/report.hpp"

using namespace examples;

int main(int argc, char** argv)
try {
    Options options(argc, argv, true);
    if (options.args.size() != 2)
        throw std::invalid_argument("Usage: scale plate|package coarse|mid|fine|finer [--tol value] [--csv]");
    const auto& name = options.args[0];
    const auto& level = options.args[1];
    auto model = make_case(name, level);
    report(name, level, options, model, solve(model, options.tolerance));
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
