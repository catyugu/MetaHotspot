#include "../examples/models.hpp"
#include <algorithm>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#endif

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: scale cube|plate even_resolution");
    std::string kind = argv[1];
    int n = std::stoi(argv[2]);
    if ((kind != "cube" && kind != "plate") || n < 2 || n%2 || n > 512)
        throw std::invalid_argument("Expected cube or plate and an even n in [2,512]");
    auto model = examples::laminate(n, kind == "plate");
    auto r = thermo::solve(model, 1e-7);
    double lo = 0, hi = 0;
    for (auto u : r.displacement) {
        lo = std::min(lo,u[2]);
        hi = std::max(hi,u[2]);
    }
    int threads = 1;
#ifdef _OPENMP
    if (r.elements.size() >= 256) threads = omp_get_max_threads();
#endif
    double rss = -1;
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) rss = usage.ru_maxrss/1024.;
#endif
    std::cout << kind << ',' << n << ',' << threads << ',' << r.elements.size() << ','
              << r.free_dofs << ',' << r.iterations << ',' << r.residual << ','
              << r.setup_seconds << ',' << r.solve_seconds << ',' << rss << ','
              << (hi-lo)*1e6 << '\n';
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
