#include "../examples/models.hpp"
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#endif

using namespace examples;

int main(int argc, char** argv)
try {
    if (argc != 3)
        throw std::invalid_argument("Usage: scale plate|package coarse|mid|fine|finer");
    std::string kind = argv[1];
    std::string level = argv[2];
    auto model = make_case(kind, level);
    auto r = thermo::solve(model, 1e-7);
    int threads = 1;
#ifdef _OPENMP
    if (r.elements.size() >= 256)
        threads = omp_get_max_threads();
#endif
    double rss = -1;
#ifdef __linux__
    rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        rss = usage.ru_maxrss / 1024.;
#endif
    std::cout << kind << ',' << level << ',' << threads << ',' << r.elements.size() << ',' << r.free_dofs << ','
              << r.iterations << ',' << r.residual << ',' << r.setup_seconds << ',' << r.solve_seconds << ',' << rss
              << ',' << warpage(model, r) << '\n';
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
