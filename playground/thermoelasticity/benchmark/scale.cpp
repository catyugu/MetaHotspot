#include "../examples/models.hpp"
#include <algorithm>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#endif

using namespace examples;

Model stack(int n)
{
    if (n % 4)
        throw std::invalid_argument("stack requires a multiple of 4");
    auto m = grid({n, n, 5}, {.01, .01, .001});
    m.axes[2] = {0, .0004, .00042, .00072, .00075, .001};
    m.materials.push_back(isotropic(.5e9, .38, 40e-6));
    m.materials.push_back(isotropic(110e9, .34, 17e-6));
    for (int i = 0; i < n * n; ++i) {
        m.region[n * n + i] = 2;
        int tile = 4 * (i % n) / n + 4 * (i / n) / n;
        m.region[2 * n * n + i] = tile % 2 ? 1 : 2;
        m.region[3 * n * n + i] = 2;
        m.region[4 * n * n + i] = 3;
    }
    m.prescribed = [](Vec p) { return p[0] == 0 ? Vec {} : Vec {NAN, NAN, NAN}; };
    return m;
}

int main(int argc, char** argv)
try {
    if (argc != 3)
        throw std::invalid_argument("Usage: scale cube|plate|stack n");
    std::string kind = argv[1];
    int n = std::stoi(argv[2]);
    if ((kind != "cube" && kind != "plate" && kind != "stack") || n < 2 || n % 2 || n > 512)
        throw std::invalid_argument("Expected cube, plate or stack and an even n in [2,512]");
    auto model = kind == "stack" ? stack(n) : laminate(n, kind == "plate");
    auto r = thermo::solve(model, 1e-7);
    double lo = 0, hi = 0;
    for (auto u : r.displacement) {
        lo = std::min(lo, u[2]);
        hi = std::max(hi, u[2]);
    }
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
    std::cout << kind << ',' << n << ',' << threads << ',' << r.elements.size() << ',' << r.free_dofs << ','
              << r.iterations << ',' << r.residual << ',' << r.setup_seconds << ',' << r.solve_seconds << ',' << rss
              << ',' << (hi - lo) * 1e6 << '\n';
}
catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
