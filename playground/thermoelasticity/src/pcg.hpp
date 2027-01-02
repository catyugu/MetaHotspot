#pragma once
#include "model.hpp"
#include <cmath>
#include <stdexcept>
namespace thermo::detail {
    using Field = std::vector<Vec>;
    inline double dot(const Field& a, const Field& b)
    {
        double sum = 0;
        for (size_t i = 0; i < a.size(); ++i)
            for (int j = 0; j < 3; ++j)
                sum += a[i][j] * b[i][j];
        return sum;
    }

    template <class Operator, class Multigrid> void pcg(
        const Operator& sys, const Multigrid& preconditioner, Field& u, SolveStats& result, double tolerance, int limit)
    {
        using namespace std;
        Field r(u.size()), p(u.size()), ap(u.size()), z(u.size());
        auto residual = [&] {
            preconditioner.multiply(u, ap);
            for (size_t i = 0; i < u.size(); ++i)
                for (int j = 0; j < 3; ++j)
                    r[i][j] = sys.active[i][j] ? sys.rhs[i][j] - ap[i][j] : 0;
            return sqrt(dot(r, r));
        };
        double initial = residual(), norm = initial, previous = 0;
        if (!isfinite(initial))
            throw runtime_error("Invalid initial residual");
        while (norm > tolerance * initial) {
            if (++result.iterations > limit)
                throw runtime_error("PCG iteration limit exceeded");
            preconditioner.apply(r, z);
            double rho = dot(r, z);
            if (!(rho > 0))
                throw runtime_error("PCG preconditioner is not positive definite");
            double beta = previous ? rho / previous : 0;
            for (size_t i = 0; i < u.size(); ++i)
                for (int j = 0; j < 3; ++j)
                    p[i][j] = z[i][j] + beta * p[i][j];
            preconditioner.multiply(p, ap);
            double curvature = dot(p, ap);
            if (!(curvature > 0))
                throw runtime_error("PCG breakdown, check constraints");
            double step = rho / curvature;
            for (size_t i = 0; i < u.size(); ++i)
                for (int j = 0; j < 3; ++j) {
                    u[i][j] += step * p[i][j];
                    if (sys.active[i][j])
                        r[i][j] -= step * ap[i][j];
                }
            previous = rho;
            norm = sqrt(dot(r, r));
            if (norm <= tolerance * initial) {
                norm = residual(); // Verify with a fresh K*u and restart if necessary.
                previous = 0;
            }
            if (!isfinite(norm))
                throw runtime_error("Nonfinite PCG residual");
        }
        result.residual = initial ? norm / initial : 0;
    }
}
