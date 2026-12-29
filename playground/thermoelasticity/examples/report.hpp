#pragma once
#include "models.hpp"
#include <charconv>
#include <format>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace examples {
    struct Options {
        std::vector<std::string> args;
        double tolerance = default_tolerance;
        bool csv = false;

        Options(int argc, char** argv, bool benchmark)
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
                else if (benchmark && arg == "--csv")
                    csv = true;
                else
                    args.push_back(arg);
            }
        }
    };

    inline std::string count_text(size_t n)
    {
        auto s = std::to_string(n);
        for (size_t i = s.size(); i > 3; i -= 3)
            s.insert(i - 3, ",");
        return s;
    }

    inline void report(const std::string& name, const std::string& level, const Options& options,
        const Model& model, const Result& r)
    {
        using std::format;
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
        double warp = warpage(model, r);
        auto& out = std::cout;
        if (options.csv) {
            out << format("{},{},{},{},{},{},{},{},{},{},{}\n", name, level, threads, r.elements.size(),
                r.free_dofs, r.iterations, r.residual, r.setup_seconds, r.solve_seconds, rss, warp);
            return;
        }

        constexpr auto line = "────────────────────────────────────────────────────────────\n";
        out << format("Thermoelasticity · {} / {}\n", name, level) << line
            << format("  Elements       {:>11}      Threads     {:>14}\n", count_text(r.elements.size()), threads)
            << format("  Free DOFs      {:>11}      Tolerance   {:>14.6g}\n", count_text(r.free_dofs), options.tolerance)
            << "\nMultigrid hierarchy\n" << line;
        auto row = [&](auto label, auto dofs, auto ratio, auto lower, auto p) {
            out << format("  {:<6}{:>12}{:>10}{:>15}{:>14}\n", label, dofs, ratio, lower, p);
        };
        row("Level", "DOFs", "Ratio", "nnz(L)", "nnz(P)");
        row("Q2", count_text(r.free_dofs), "—", "—", "—");
        size_t previous = r.free_dofs, total = 0;
        for (size_t i = 0; i < r.hierarchy.size(); ++i) {
            auto [n, lower, p] = r.hierarchy[i];
            row(i ? format("AMG{}", i) : "Q1", count_text(n), format("{:.2f}×", double(previous) / n),
                lower ? count_text(lower) : "—", p ? count_text(p) : "—");
            total += n;
            previous = n;
        }
        out << format("\n  Grid complexity     {:>8.3f}\n", 1. + double(total) / r.free_dofs)
            << format("  AMG grid complexity {:>8.3f}\n", double(total) / r.hierarchy.front().dofs)
            << "\nPCG · Converged\n" << line
            << format("  Iterations        {:>10}\n", r.iterations)
            << format("  Relative residual {:>10.2e}\n", r.residual)
            << format("  Setup             {:>10.3f} s\n", r.setup_seconds)
            << format("  Solve             {:>10.3f} s", r.solve_seconds);
        if (r.iterations)
            out << format("     {:.1f} ms/iter", 1000 * r.solve_seconds / r.iterations);
        out << format("\n  Total             {:>10.3f} s\n", r.setup_seconds + r.solve_seconds)
            << format("  Peak memory       {:>10}\n", rss < 0 ? "N/A" : format("{:.1f} MiB", rss))
            << format("\n  Warpage           {:>10.5f} µm\n", warp);
    }
}
