#pragma once

#include "linear/solver.hpp"
#include "metahotspot_c_api.h"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace experiment {
    using Matrix = Eigen::MatrixXd;
    using Vector = Eigen::VectorXd;
    using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor, mhs_sparse_index_t>;
    using Clock = std::chrono::steady_clock;
    constexpr std::array dims {60, 60, 34};
    constexpr int n = dims[0] * dims[1] * dims[2], ports = 8, terms = 8;
    constexpr double dx = 0.0002;
    constexpr std::array<std::array<int, 3>, 2> lo {{{6, 8, 24}, {39, 37, 24}}};
    constexpr std::array<std::array<int, 3>, 2> hi {{{21, 23, 30}, {54, 52, 30}}};
    constexpr double htc_min = 100., htc_max = 10000.;

    struct Spectrum {
        double lower, upper;
        std::vector<double> shifts;
    };

    inline double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
    inline int cell(int i, int j, int k) { return (i * dims[1] + j) * dims[2] + k; }
    inline double conductance(double h) { return dx * dx / (1 / h + dx / 20); }
    struct Condition {
        std::array<double, 6> h;
        double shift;
        bool operator==(const Condition&) const = default;
        std::array<double, terms> coefficients() const
        {
            std::array<double, terms> a {1., shift};
            for (int j = 0; j < 6; ++j) a[j + 2] = conductance(h[j]);
            return a;
        }
    };
    inline Condition anchor(double shift)
    {
        const double h = std::sqrt(htc_min * htc_max);
        return {{h, h, h, h, h, h}, shift};
    }

    // Seven-dimensional digitally shifted Sobol sequence (Joe-Kuo direction numbers).
    // The seventh dimension is used only by the independent holdout set.
    inline std::vector<Condition> conditions(unsigned seed, bool test, const Spectrum& spectrum)
    {
        constexpr std::array<unsigned, 7> poly {1, 3, 7, 11, 13, 19, 25};
        constexpr unsigned initial[7][4] {{1}, {1}, {1, 3}, {1, 3, 1}, {1, 1, 1}, {1, 1, 3, 3}, {1, 3, 5, 13}};
        std::mt19937 rng(seed);
        std::uint32_t v[7][32] {}, scramble[7] {};
        for (unsigned d = 0; d < 7; ++d) {
            scramble[d] = rng();
            const unsigned degree = std::bit_width(poly[d]) - 1;
            for (unsigned j = 0; j < 32; ++j) {
                if (d == 0) v[d][j] = std::uint32_t{1} << (31 - j);
                else if (j < degree) v[d][j] = initial[d][j] << (31 - j);
                else {
                    v[d][j] = v[d][j - degree] ^ (v[d][j - degree] >> degree);
                    for (unsigned k = 1; k < degree; ++k)
                        if ((poly[d] >> (degree - k)) & 1u) v[d][j] ^= v[d][j - k];
                }
            }
        }
        std::vector<Condition> out;
        for (unsigned i = 0; i < (test ? 16u : 32u); ++i) {
            Condition p {};
            const unsigned gray = i ^ (i >> 1);
            for (unsigned d = 0; d < 7; ++d) {
                auto bits = scramble[d];
                for (unsigned j = 0; j < 32; ++j) if ((gray >> j) & 1u) bits ^= v[d][j];
                const double q = std::ldexp(static_cast<double>(bits), -32);
                if (d < 6) p.h[d] = std::exp(std::lerp(std::log(htc_min), std::log(htc_max), q));
                else if (test) p.shift = q < .2 ? 0. : std::exp(std::lerp(
                    std::log(spectrum.lower), std::log(spectrum.upper), (q - .2) / .8));
            }
            out.push_back(p);
        }
        if (test) {
            out.push_back({{htc_min, htc_max, htc_max, htc_min, htc_min, htc_max}, 0});
            out.push_back({{htc_max, htc_min, htc_min, htc_max, htc_max, htc_min}, spectrum.lower});
            out.push_back({{htc_min, htc_min, htc_max, htc_max, htc_min, htc_max},
                std::exp((std::log(spectrum.lower) + std::log(spectrum.upper)) / 2)});
            out.push_back({{htc_max, htc_max, htc_max, htc_max, htc_max, htc_max}, spectrum.upper});
            return out;
        }
        out.push_back({{htc_min, htc_min, htc_min, htc_min, htc_min, htc_min}, 0});
        out.push_back({{htc_max, htc_max, htc_max, htc_max, htc_max, htc_max}, 0});
        out.push_back({{htc_min, htc_max, htc_min, htc_max, htc_min, htc_max}, 0});
        out.push_back({{htc_max, htc_min, htc_max, htc_min, htc_max, htc_min}, 0});
        std::vector<Condition> candidates;
        candidates.reserve(out.size() * spectrum.shifts.size());
        for (const double shift : spectrum.shifts)
            for (auto p : out) {
                p.shift = shift;
                candidates.push_back(p);
            }
        return candidates;
    }

    inline void check(mhs_status_t status)
    {
        if (status != MHS_OK) throw std::runtime_error(mhs_last_error());
    }
    struct Operators { Sparse K; Vector mass, rhs; };
    inline Operators assemble(const Condition& p, double die)
    {
        mhs_model_t* raw = nullptr;
        check(mhs_model_create(&raw));
        const std::unique_ptr<mhs_model_t, decltype(&mhs_model_destroy)> model(raw, mhs_model_destroy);
        std::array<std::vector<double>, 3> grid;
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i <= dims[a]; ++i) grid[a].push_back(i * dx);
        check(mhs_model_set_cartesian_mesh(raw, grid[0].size(), grid[0].data(), grid[1].size(), grid[1].data(),
            grid[2].size(), grid[2].data()));
        mhs_index_t bulk, solid;
        const auto k = std::to_string(die);
        check(mhs_model_add_material(raw, "bulk", "10", "10", "10", "2500", "800", MHS_MATERIAL_SOLID, nullptr, &bulk));
        check(mhs_model_add_material(raw, "die", k.c_str(), k.c_str(), k.c_str(), "2500", "800", MHS_MATERIAL_SOLID, nullptr, &solid));
        auto volume = [&](mhs_index_t material, mhs_index_t source, const std::array<int, 3>& a, const std::array<int, 3>& b) {
            mhs_index_t id;
            check(mhs_model_add_volume(raw, material, source, &id));
            std::array<double, 3> min {}, max {};
            for (int i = 0; i < 3; ++i) { min[i] = a[i] * dx; max[i] = b[i] * dx; }
            check(mhs_model_volume_add_box(raw, id, MHS_GEOM_ADD, min.data(), max.data()));
        };
        volume(bulk, MHS_INVALID_INDEX, {0, 0, 0}, dims);
        for (int i = 0; i < 2; ++i) {
            mhs_index_t source;
            check(mhs_model_add_source(raw, "1/(15*15*6*0.0002^3)", &source));
            volume(solid, source, lo[i], hi[i]);
        }
        for (int a = 0; a < 3; ++a) {
            const int b = a == 0 ? 1 : 0, c = a == 2 ? 1 : 2;
            for (int j = 0; j < 2; ++j) {
                const mhs_surface_region_t face {a, j * dims[a] * dx, {0., dims[b] * dx, 0., dims[c] * dx}};
                check(mhs_model_add_convection(raw, &face, 1, std::to_string(p.h[2 * a + j]).c_str(), "300"));
            }
        }
        mhs_compiled_t* compiled_raw = nullptr;
        check(mhs_model_compile(raw, &compiled_raw));
        const std::unique_ptr<mhs_compiled_t, decltype(&mhs_compiled_destroy)> compiled(compiled_raw, mhs_compiled_destroy);
        mhs_operators_t* ops_raw = nullptr;
        const Vector T = Vector::Constant(n, 300.);
        check(mhs_compiled_assemble(compiled_raw, T.data(), n, 0., &ops_raw));
        const std::unique_ptr<mhs_operators_t, decltype(&mhs_operators_destroy)> ops(ops_raw, mhs_operators_destroy);
        mhs_operators_info_t info {};
        check(mhs_operators_get_info(ops_raw, &info));
        if (info.state_count != n) throw std::runtime_error("Unexpected SDK state count");
        auto copy = [&](auto fn, std::size_t nnz) -> Sparse {
            std::vector<mhs_sparse_index_t> row(n + 1), col(nnz);
            std::vector<double> values(nnz);
            check(fn(ops_raw, row.data(), row.size(), col.data(), col.size(), values.data(), values.size()));
            return Eigen::Map<const Sparse>(n, n, nnz, row.data(), col.data(), values.data());
        };
        Sparse K = copy(mhs_operators_copy_k, info.k_nnz), C = copy(mhs_operators_copy_c, info.c_nnz);
        Vector mass = C.diagonal(), rhs(n);
        if ((C - Sparse(mass.asDiagonal())).norm() > 1e-12 * C.norm()) throw std::runtime_error("Expected diagonal capacity");
        check(mhs_operators_copy_rhs(ops_raw, rhs.data(), n));
        return {std::move(K), std::move(mass), std::move(rhs)};
    }

    struct Thermal {
        Sparse K0;
        Vector mass;
        Matrix faces = Matrix::Zero(n, 6), B = Matrix::Zero(n, ports);
        std::array<int, 6> points {};
        explicit Thermal(double die)
        {
            for (int i = 0; i < dims[0]; ++i) for (int j = 0; j < dims[1]; ++j) for (int k = 0; k < dims[2]; ++k) {
                const int id = cell(i, j, k);
                const std::array xyz {i, j, k};
                for (int a = 0; a < 3; ++a) {
                    if (xyz[a] == 0) faces(id, 2 * a) = 1.;
                    if (xyz[a] == dims[a] - 1) faces(id, 2 * a + 1) = 1.;
                }
                for (int a = 0; a < 2; ++a) {
                    bool inside = true;
                    for (int b = 0; b < 3; ++b) inside &= xyz[b] >= lo[a][b] && xyz[b] < hi[a][b];
                    if (inside) B(id, a) = 1.;
                }
            }
            B.rightCols(6) = faces;
            for (int j = 0; j < ports; ++j) B.col(j) /= B.col(j).sum();
            for (int a = 0; a < 2; ++a) {
                points[3 * a] = cell((lo[a][0] + hi[a][0] - 1) / 2, (lo[a][1] + hi[a][1] - 1) / 2, (lo[a][2] + hi[a][2] - 1) / 2);
                points[3 * a + 1] = cell(lo[a][0], lo[a][1], lo[a][2]);
                points[3 * a + 2] = cell(hi[a][0] - 1, hi[a][1] - 1, hi[a][2] - 1);
            }
            auto op = assemble(anchor(0), die);
            K0 = std::move(op.K); mass = std::move(op.mass);
            K0.diagonal() -= diagonal(anchor(0));
            for (const Condition p : {Condition{{100, 10000, 200, 8000, 500, 4000}, 0}, Condition{{10000, 10000, 10000, 10000, 10000, 10000}, 0}}) {
                const auto ref = assemble(p, die);
                const Vector load = B.leftCols(2).rowwise().sum();
                const double matrix_error = (ref.K - matrix(p)).norm() / ref.K.norm();
                const double load_error = (ref.rhs - ref.K * Vector::Constant(n, 300.) - load).norm() / load.norm();
                if (matrix_error > 1e-10 || load_error > 1e-8 || (ref.mass - mass).norm() > 1e-12 * mass.norm())
                    throw std::runtime_error("Parameterized operator disagrees with independent SDK assembly");
            }
        }
        Vector diagonal(const Condition& p) const
        {
            const auto a = p.coefficients();
            return faces * Eigen::Map<const Vector>(a.data() + 2, 6) + p.shift * mass;
        }
        Sparse matrix(const Condition& p) const
        {
            Sparse A = K0; A.diagonal() += diagonal(p); return A;
        }
        Matrix apply(int t, const Matrix& x) const
        {
            if (t == 0) return K0 * x;
            if (t == 1) return mass.asDiagonal() * x;
            return faces.col(t - 2).asDiagonal() * x;
        }
        Matrix observe(const Matrix& x) const
        {
            Matrix y(14, x.cols());
            for (int i = 0; i < 6; ++i) y.row(i) = x.row(points[i]);
            y.bottomRows(ports).noalias() = B.transpose() * x;
            return y;
        }
        Vector load_scale(const Condition& p) const
        {
            Vector scale(ports); scale.head(2).setConstant(4.);
            for (int i = 0; i < 6; ++i) scale[i + 2] = 5. * conductance(p.h[i]) * faces.col(i).sum();
            return scale;
        }
    };

    struct Stats { int setups = 0, solves = 0, iterations = 0; double setup_s = 0., solve_s = 0.; };
    struct Solvers {
        const Thermal& m;
        Stats stats;
        std::vector<std::pair<Condition, mhs::linear::SolverPtr>> cache;
        Matrix solve(const Condition& p, const Matrix& rhs)
        {
            auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& entry) { return entry.first == p; });
            if (it == cache.end()) {
                auto start = Clock::now();
                auto solver = mhs::linear::create_solver({mhs::linear::SolverType::Amg, {1e-9, 1000}});
                const Sparse A = m.matrix(p);
                const auto nnz = static_cast<std::size_t>(A.nonZeros());
                solver->compute({n, n, {A.outerIndexPtr(), n + 1}, {A.innerIndexPtr(), nnz}, {A.valuePtr(), nnz}});
                if (cache.size() == 4) cache.erase(cache.begin());
                cache.emplace_back(p, std::move(solver)); it = std::prev(cache.end());
                ++stats.setups; stats.setup_s += elapsed(start);
            }
            Matrix x = Matrix::Zero(n, rhs.cols());
            for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
                auto start = Clock::now();
                const auto r = it->second->solve({rhs.col(j).data(), n}, {x.col(j).data(), n});
                if (!r.success || !x.col(j).allFinite()) throw std::runtime_error("AMG response solve failed");
                ++stats.solves; stats.iterations += r.iterations; stats.solve_s += elapsed(start);
            }
            return x;
        }
    };
} // namespace experiment
