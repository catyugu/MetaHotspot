#pragma once
#include "cases/stack.hpp"
#include <iomanip>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// psapi.h requires the Windows SDK types declared above.
#include <psapi.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace examples {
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

    using namespace thermo;
    template <int P> void report(const std::string& name, const Model& m, const Result<P>& r, double tol, bool json)
    {
        using namespace std;
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        double peak = peak_mib(), u = 0, vm = 0;
        for (auto [x, y, z] : r.displacement)
            u = max(u, hypot(x, y, z));
        for (auto& e : r.elements)
            for (auto [a, b, c, d, f, g] : stress(m, r, e)) {
                double v
                    = ((a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a)) * .5 + 3 * (d * d + f * f + g * g);
                vm = max(vm, sqrt(v));
            }
        size_t grid = 0, op = 0;
        for (auto l : r.hierarchy) {
            grid += l.dofs;
            op += l.operator_nnz;
        }
        auto& [x, y, z] = m.axes;
        auto field = [&](const char* key, auto value) {
            if (json)
                cout << ",\"" << key << "\":" << value;
            else
                cout << key << " = " << value << '\n';
        };
        cout << setprecision(json ? 17 : 9);
        if (json)
            cout << "{\"case\":\"" << name << "\"";
        if (json)
            cout << ",\"revision\":\"" << THERMO_REVISION << "\"";
        else
            cout << name << "\n";
        field("order", P);
        field("threads", threads);
        field("tol", tol);
        field("nx", x.size() - 1);
        field("ny", y.size() - 1);
        field("nz", z.size() - 1);
        field("elements", r.elements.size());
        field("nodes", r.points.size());
        field("dofs", r.free_dofs);
        field("iterations", r.iterations);
        field("residual", r.residual);
        field("setup_s", r.setup_seconds);
        field("solve_s", r.solve_seconds);
        field("total_s", r.setup_seconds + r.solve_seconds);
        field("ms_per_iter", r.iterations ? 1000 * r.solve_seconds / r.iterations : 0);
        field("peak_mib", peak);
        field("grid_complexity", double(grid) / r.free_dofs);
        field("operator_complexity", double(op) / r.hierarchy.front().operator_nnz);
        field("displacement_um", u * 1e6);
        field("von_mises_mpa", vm * 1e-6);
        vector<int> layers(m.materials.size());
        size_t plane = (x.size() - 1) * (y.size() - 1);
        for (size_t k = 0; k + 1 < z.size(); ++k)
            for (size_t i = k * plane; i < (k + 1) * plane; ++i)
                if (m.region[i] >= 0) {
                    ++layers[m.region[i]];
                    break;
                }
        cout << (json ? ",\"layers\":[" : "Layer cells: ");
        for (size_t i = 0; i < layers.size(); ++i)
            cout << (i ? "," : "") << layers[i];
        cout << (json ? "],\"levels\":[" : "\nLevel      DOFs      nnz(A)      nnz(P)\n");
        for (size_t i = 0; i < r.hierarchy.size(); ++i) {
            auto [n, a, p] = r.hierarchy[i];
            if (json)
                cout << (i ? "," : "") << "{\"dofs\":" << n << ",\"operator_nnz\":" << a
                     << ",\"prolongation_nnz\":" << p << "}";
            else
                cout << setw(5) << i << setw(10) << n << setw(12) << a << setw(12) << p << '\n';
        }
        if (json)
            cout << "]}\n";
    }
}
