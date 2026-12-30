#pragma once
#include "models.hpp"
#include <charconv>
#include <iomanip>
#include <string_view>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace examples {
    struct Options {
        std::vector<std::string> args;
        double tolerance = default_tolerance;

        Options(int argc, char** argv)
        {
            for (int i = 1; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--tol") {
                    if (++i == argc)
                        throw std::invalid_argument("Missing --tol value");
                    std::string_view value = argv[i];
                    auto end = value.data() + value.size();
                    auto [ptr, ec] = std::from_chars(value.data(), end, tolerance);
                    if (ec != std::errc{} || ptr != end || !(tolerance > 0 && tolerance < 1))
                        throw std::invalid_argument("Expected 0 < --tol < 1");
                }
                else if (arg.starts_with("-"))
                    throw std::invalid_argument("Unknown option: " + arg);
                else
                    args.push_back(arg);
            }
        }
    };

    inline double peak_mib()
    {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters {};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
            return counters.PeakWorkingSetSize / 1048576.;
#elif defined(__linux__) || defined(__APPLE__)
        rusage usage {};
        if (getrusage(RUSAGE_SELF, &usage) == 0)
#ifdef __APPLE__
            return usage.ru_maxrss / 1048576.;
#else
            return usage.ru_maxrss / 1024.;
#endif
#endif
        return 0;
    }

    inline void report(const std::string& name, const std::string& level, const Options& options,
        const Model& model, const Result& r)
    {
        using namespace std;
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        cout << name << '/' << level << "  " << r.elements.size() << " elements  " << threads
             << " threads  tol=" << options.tolerance << "\n\n"
             << "Level        DOFs    Ratio       nnz(L)       nnz(P)\n"
             << "Q2     " << setw(10) << r.free_dofs << '\n' << fixed << setprecision(2);
        size_t previous = r.free_dofs, total = 0;
        for (size_t i = 0; i < r.hierarchy.size(); ++i) {
            auto [n, lower, p] = r.hierarchy[i];
            cout << left << setw(7) << (i ? "AMG" + to_string(i) : "Q1") << right << setw(10) << n
                 << setw(8) << double(previous) / n << 'x';
            if (p)
                cout << setw(13) << lower << setw(13) << p;
            cout << '\n';
            total += n;
            previous = n;
        }
        cout << setprecision(3) << "Grid complexity  Q2=" << 1. + double(total) / r.free_dofs
             << "  Q1=" << double(total) / r.hierarchy.front().dofs << "\n\n"
             << "PCG    " << r.iterations << " iterations  residual=" << scientific << setprecision(2)
             << r.residual << fixed << setprecision(3) << "\nTime   setup=" << r.setup_seconds
             << " s  solve=" << r.solve_seconds << " s  total=" << r.setup_seconds + r.solve_seconds << " s";
        if (r.iterations)
            cout << "  " << setprecision(1) << 1000 * r.solve_seconds / r.iterations << " ms/iter";
        cout << "\nWarp   " << setprecision(5) << warpage(model, r) << " um";
        if (double peak = peak_mib())
            cout << "  peak=" << setprecision(1) << peak << " MiB";
        cout << '\n';
    }
}
