#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

namespace mhs::compiler::fluid {
    // Fully developed rectangular Stokes permeability (odd Fourier modes).
    inline double rectangular_permeability(double a, double b)
    {
        if (a > b)
            std::swap(a, b);
        constexpr double pi = std::numbers::pi;
        double sum = 0;
        for (int n = 1; n < 40; n += 2)
            sum += std::tanh(n * pi * b / (2 * a)) / std::pow(static_cast<double>(n), 5);
        return a * a / 12 * (1 - 192 * a / (std::pow(pi, 5) * b) * sum);
    }

    inline double parabolic_moment(double left, double right, double h)
    {
        const double H = left + right;
        left /= H;
        right /= H;
        h /= H;
        const double mean = left * right - h * h / 12;
        const double diff = left - right;
        return 1 + (diff * diff * h * h / 12 + h * h * h * h / 180) / (mean * mean);
    }

    inline double screened_moment(double left, double right, double h, double ell)
    {
        const double t = h / ell;
        const double a = std::max(0.0, (left - h / 2) / ell);
        const double b = std::max(0.0, (right - h / 2) / ell);
        if (t < 0.01) {
            // Integrate the smooth local profile without cancellation at a wall.
            constexpr double offset = 0.3872983346207417;
            constexpr double nodes[] = {0.5 - offset, 0.5, 0.5 + offset};
            constexpr double weights[] = {5.0 / 18, 4.0 / 9, 5.0 / 18};
            double mean = 0, second = 0;
            for (int i = 0; i < 3; ++i) {
                const double w = std::expm1(-a - nodes[i] * t) * std::expm1(-b - (1 - nodes[i]) * t);
                mean += weights[i] * w;
                second += weights[i] * w * w;
            }
            return second / (mean * mean);
        }
        const double x = std::exp(-a), y = std::exp(-b), z = std::exp(-a - b - t);
        const double den = 1 + z;
        const double m = (-std::expm1(-t) / t) * (x + y) / den;
        const double m2 = ((-std::expm1(-2 * t) / (2 * t)) * (x * x + y * y) + 2 * z) / (den * den);
        return 1 + std::max(0.0, m2 - m * m) / ((1 - m) * (1 - m));
    }

    // Fluid-side areal resistance is this length divided by conductivity.
    // H1 slit closure relative to the cell volume mean, recovering TPFA as h/H -> 0.
    inline double wall_resistance_length(double h, double H)
    {
        const double delta = h / H;
        return h / 2 * (1 - delta * delta + 0.4 * delta * delta * delta);
    }
}
