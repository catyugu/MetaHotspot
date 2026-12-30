#include "thermo.hpp"
#include "preconditioner.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <memory>
#include <cmath>
#include <stdexcept>

namespace thermo {
    using namespace std;

    static void validate_stiffness(const Matrix& c)
    {
        Matrix l {};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                if (!isfinite(c[i][j]) || c[i][j] != c[j][i])
                    throw invalid_argument("Expected symmetric stiffness");
                double v = c[i][j];
                for (int p = 0; p < j; ++p)
                    v -= l[i][p] * l[j][p];
                if (i == j && !(v > 0))
                    throw invalid_argument("Stiffness is not positive definite");
                l[i][j] = i == j ? sqrt(v) : v / l[j][j];
            }
        }
    }

    Voigt Material::thermal_strain(double t) const
    {
        // Two-point Gauss integration is exact through cubic CTE laws.
        double h = (t - reference) / 2;
        auto left = alpha(reference + h * (1 - sqrt(1. / 3)));
        auto right = alpha(reference + h * (1 + sqrt(1. / 3)));
        Voigt strain;
        for (int i = 0; i < 6; ++i) {
            strain[i] = h * (left[i] + right[i]);
            if (!isfinite(strain[i]))
                throw invalid_argument("Invalid thermal strain");
        }
        return strain;
    }

    namespace {
        using Local = array<Vec, 27>;
        using Field = vector<Vec>;
        using Clock = chrono::steady_clock;

        int id(Index i, Index n) { return i[0] + n[0] * (i[1] + n[1] * i[2]); }
        Index digit(int k) { return {k % 3, k / 3 % 3, k / 9}; }

        struct Basis {
            Local gradient;
            double weight;
        };

        // Reference cell [0,1]^3. The same basis serves integration and stress recovery.
        array<Basis, 27> basis(bool gauss)
        {
            double h = gauss ? sqrt(0.15) : 0.5;
            Vec x {0.5 - h, 0.5, 0.5 + h}, w {5. / 18, 4. / 9, 5. / 18};
            array<Basis, 27> result;
            for (int q = 0; q < 27; ++q) {
                auto [i, j, k] = digit(q);
                result[q].weight = w[i] * w[j] * w[k];
                for (int a = 0; a < 27; ++a) {
                    Vec f, d;
                    for (int r = 0; r < 3; ++r) {
                        double s = x[digit(q)[r]];
                        int m = digit(a)[r];
                        f[r] = Vec {(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)}[m];
                        d[r] = Vec {4 * s - 3, 4 - 8 * s, 4 * s - 1}[m];
                    }
                    result[q].gradient[a] = {d[0] * f[1] * f[2], f[0] * d[1] * f[2], f[0] * f[1] * d[2]};
                }
            }
            return result;
        }

        double interpolate(const array<double, 8>& t, Vec x)
        {
            auto face = [&](int i) { return lerp(lerp(t[i], t[i + 1], x[0]), lerp(t[i + 2], t[i + 3], x[0]), x[1]); };
            return lerp(face(0), face(4), x[2]);
        }

        Vec size_of(const Result& r, const Element& e)
        {
            Vec h;
            for (int d = 0; d < 3; ++d)
                h[d] = r.points[e.nodes[26]][d] - r.points[e.nodes[0]][d];
            return h;
        }

        using Jacobian = Eigen::Matrix3d;
        Jacobian inverse_map(const Result& r, const Element& e, const Local& g, double& det)
        {
            Jacobian j = Jacobian::Zero();
            Eigen::Map<const Eigen::Vector3d> origin(r.points[e.nodes[0]].data());
            for (int a = 0; a < 27; ++a) {
                Eigen::Map<const Eigen::Vector3d> point(r.points[e.nodes[a]].data());
                j.noalias() += (point - origin) * Eigen::Map<const Eigen::RowVector3d>(g[a].data());
            }
            det = j.determinant();
            if (!(det > 0 && isfinite(det)))
                throw invalid_argument("Nonpositive or invalid element Jacobian");
            return j.inverse().transpose();
        }

        template <size_t N> void transform_gradients(array<Vec, N>& g, const Jacobian& map)
        {
            for (auto& a : g) {
                Eigen::Map<Eigen::Vector3d> v(a.data());
                v = map * v;
            }
        }

        struct Kernel {
            static Voigt multiply(const Matrix& c, const Voigt& v)
            {
                Voigt s {};
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        s[i] += c[i][j] * v[j];
                return s;
            }

            // Form all nine derivatives on the reference cell before scaling columns.
            static Voigt strain(const Local& u, const Local& g, Vec inv)
            {
                array<Vec, 3> du {};
                for (int a = 0; a < 27; ++a)
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            du[i][j] += u[a][i] * g[a][j];
                for (auto& row : du)
                    for (int j = 0; j < 3; ++j)
                        row[j] *= inv[j];
                return {du[0][0], du[1][1], du[2][2], du[1][2] + du[2][1], du[0][2] + du[2][0], du[0][1] + du[1][0]};
            }

            static void scatter_stress(Local& f, const Local& g, Voigt s, Vec inv)
            {
                const auto [xx, yy, zz, yz, xz, xy] = s;
                array<Vec, 3> rows {{{xx, xy, xz}, {xy, yy, yz}, {xz, yz, zz}}};
                for (auto& row : rows)
                    for (int j = 0; j < 3; ++j)
                        row[j] *= inv[j];
                for (int a = 0; a < 27; ++a)
                    for (int i = 0; i < 3; ++i)
                        f[a][i] += rows[i][0] * g[a][0] + rows[i][1] * g[a][1] + rows[i][2] * g[a][2];
            }

            struct Cell {
                Vec inv;
                array<Matrix, 27> weighted;
                unique_ptr<array<Jacobian, 27>> maps;
            };

            vector<Cell> data;
            detail::FreeMask active;
            array<Local, 27> gradients;
            void apply_cell(const Cell& cell, const Local& local, Local& f) const
            {
                Local mapped;
                for (int q = 0; q < 27; ++q) {
                    if (cell.maps) {
                        mapped = gradients[q];
                        transform_gradients(mapped, (*cell.maps)[q]);
                    }
                    const auto& g = cell.maps ? mapped : gradients[q];
                    auto s = multiply(cell.weighted[q], strain(local, g, cell.inv));
                    scatter_stress(f, g, s, cell.inv);
                }
            }
            // Exact Q1 Galerkin integrals on the original Q2 Gauss rule and constitutive data.
            // The local 24x24 work array is only a per-thread quadrature accumulator, never stored across cells.
            void q1_blocks(const Result& result, const array<vector<int>, 8>& colors, const detail::Q1Emit& emit) const
            {
                constexpr int v[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
                array<array<Vec, 8>, 27> ref;
                for (int q = 0; q < 27; ++q) {
                    auto a = digit(q);
                    Vec x {0.5 + sqrt(.15) * (a[0] - 1), 0.5 + sqrt(.15) * (a[1] - 1), 0.5 + sqrt(.15) * (a[2] - 1)};
                    for (int n = 0; n < 8; ++n) {
                        Vec f, d;
                        for (int i = 0; i < 3; ++i) {
                            bool b = (n >> i) & 1;
                            f[i] = b ? x[i] : 1 - x[i];
                            d[i] = b ? 1. : -1.;
                        }
                        ref[q][n] = {d[0] * f[1] * f[2], f[0] * d[1] * f[2], f[0] * f[1] * d[2]};
                    }
                }
#pragma omp parallel
                {
                    for (const auto& group : colors) {
#pragma omp for schedule(static)
                        for (int l = 0; l < int(group.size()); ++l) {
                            int k = group[l];
                            const auto& cell = data[k];
                            const auto& e = result.elements[k];
                            int ids[8];
                            for (int a = 0; a < 8; ++a)
                                ids[a] = e.nodes[detail::corners[a]];
                            Eigen::Matrix<double, 24, 24> local = Eigen::Matrix<double, 24, 24>::Zero();
                            Eigen::Matrix<double, 6, 24> b;
                            for (int q = 0; q < 27; ++q) {
                                auto grad = ref[q];
                                if (cell.maps)
                                    transform_gradients(grad, (*cell.maps)[q]);
                                b.setZero();
                                for (int a = 0; a < 8; ++a)
                                    for (int i = 0; i < 3; ++i)
                                        for (int j = 0; j < 3; ++j)
                                            b(v[i][j], 3 * a + i) = grad[a][j] * cell.inv[j];
                                Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> c(
                                    cell.weighted[q][0].data());
                                Eigen::Matrix<double, 6, 24> cb = c * b;
                                local.noalias() += b.transpose() * cb;
                            }
                            for (int i = 0; i < 8; ++i)
                                for (int j = 0; j <= i; ++j) {
                                    array<Vec, 3> block;
                                    for (int a = 0; a < 3; ++a)
                                        for (int b = 0; b < 3; ++b)
                                            block[a][b]
                                                = .5 * (local(3 * i + a, 3 * j + b) + local(3 * j + b, 3 * i + a));
                                    emit(ids[i], ids[j], block);
                                }
                        }
                    }
                }
            }
            // Each axial edge has exactly one endpoint at the midpoint along its axis.
            // Accumulate it once per cell. Same-color cells share no nodes.
            void fine_blocks(const Result& result, const array<vector<int>, 8>& colors, const detail::Emit& emit) const
            {
                for (const auto& group : colors) {
#pragma omp parallel for schedule(static)
                    for (int k0 = 0; k0 < int(group.size()); ++k0) {
                        int k = group[k0];
                        const auto& cell = data[k];
                        const auto& nodes = result.elements[k].nodes;
                        array<Local, 27> mapped;
                        if (cell.maps) {
                            mapped = gradients;
                            for (int q = 0; q < 27; ++q)
                                transform_gradients(mapped[q], (*cell.maps)[q]);
                        }
                        const auto& physical = cell.maps ? mapped : gradients;
                        for (int a = 0; a < 27; ++a) {
                            std::array<Vec, 3> block[4] {};
                            int pick[4] = {a}, count = 1;
                            for (int d : {1, 3, 9}) {
                                int digit = a / d % 3;
                                if (digit != 1)
                                    pick[count++] = a + (1 - digit) * d;
                            }
                            for (int component = 0; component < 3; ++component) {
                                Vec accum[4] {};
                                for (int q = 0; q < 27; ++q) {
                                    const auto& g = physical[q];
                                    double x = g[a][0] * cell.inv[0], y = g[a][1] * cell.inv[1],
                                           z = g[a][2] * cell.inv[2];
                                    Voigt v = component == 0 ? Voigt {x, 0, 0, 0, z, y}
                                        : component == 1     ? Voigt {0, y, 0, z, 0, x}
                                                             : Voigt {0, 0, z, y, x, 0};
                                    auto [xx, yy, zz, yz, xz, xy] = multiply(cell.weighted[q], v);
                                    for (int j = 0; j < count; j++) {
                                        auto& b = g[pick[j]];
                                        double X = b[0] * cell.inv[0], Y = b[1] * cell.inv[1], Z = b[2] * cell.inv[2];
                                        accum[j][0] += xx * X + xy * Y + xz * Z;
                                        accum[j][1] += xy * X + yy * Y + yz * Z;
                                        accum[j][2] += xz * X + yz * Y + zz * Z;
                                    }
                                }
                                for (int j = 0; j < count; ++j)
                                    for (int v = 0; v < 3; ++v)
                                        block[j][v][component] = accum[j][v];
                            }
                            for (int j = 0; j < count; ++j) {
                                int delta = abs(pick[j] - a);
                                emit(nodes[pick[j]], nodes[a],
                                    j == 0           ? -1
                                        : delta == 1 ? 0
                                        : delta == 3 ? 1
                                                     : 2,
                                    block[j]);
                            }
                        }
                    }
                }
            }
            void apply(const Result& result, const array<vector<int>, 8>& colors, const Field& u, Field& out) const
            {
                fill(out.begin(), out.end(), Vec {});
                // Same-color cells have disjoint Q2 nodes, so scatter needs no atomics.
#ifdef _OPENMP
#pragma omp parallel if (data.size() >= 256)
#endif
                {
                    for (const auto& group : colors) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (int l = 0; l < int(group.size()); ++l) {
                            int k = group[l];
                            const auto& cell = data[k];
                            const auto& nodes = result.elements[k].nodes;
                            Local local, f {};
                            bool nonzero = false;
                            for (int a = 0; a < 27; ++a) {
                                local[a] = u[nodes[a]];
                                nonzero |= local[a] != Vec {};
                            }
                            if (!nonzero)
                                continue;
                            apply_cell(cell, local, f);
                            for (int a = 0; a < 27; ++a)
                                for (int j = 0; j < 3; ++j)
                                    out[nodes[a]][j] += f[a][j];
                        }
                    }
                }
            }
        };

        struct System : Kernel {
            Result result;
            Field rhs;
            Index fine;
            vector<int> order;

            array<vector<int>, 8> colors;
            const array<Basis, 27> rule = basis(true);

            void setup(const Model& model)
            {
                for (const auto& m : model.materials)
                    if (!isfinite(m.reference) || !m.stiffness || !m.alpha)
                        throw invalid_argument("Invalid material");
                Index n;
                for (int d = 0; d < 3; ++d) {
                    const auto& axis = model.axes[d];
                    if (axis.size() < 2 || !isfinite(axis[0]))
                        throw invalid_argument("Invalid axis");
                    for (size_t i = 1; i < axis.size(); ++i)
                        if (!isfinite(axis[i]) || axis[i] <= axis[i - 1])
                            throw invalid_argument("Axes must strictly increase");
                    n[d] = int(axis.size());
                    fine[d] = 2 * n[d] - 1;
                }
                if ((!model.vertices.empty() && model.vertices.size() != model.temperature.size())
                    || model.temperature.size() != static_cast<size_t>(n[0]) * n[1] * n[2]
                    || model.region.size() != static_cast<size_t>(n[0] - 1) * (n[1] - 1) * (n[2] - 1))
                    throw invalid_argument("Mismatched grid data");
                vector<int> ids(static_cast<size_t>(fine[0]) * fine[1] * fine[2], -1);
                size_t cursor = 0;
                for (int k = 0; k < n[2] - 1; ++k)
                    for (int j = 0; j < n[1] - 1; ++j)
                        for (int i = 0; i < n[0] - 1; ++i) {
                            int region = model.region[cursor++];
                            if (region == -1)
                                continue;
                            array<double, 8> t;
                            for (int a = 0; a < 8; ++a) {
                                t[a] = model.temperature[id({i + a % 2, j + a / 2 % 2, k + a / 4}, n)];
                                if (!isfinite(t[a]))
                                    throw out_of_range("Invalid vertex temperature");
                            }
                            Element e {};
                            e.region = region;
                            for (int a = 0; a < 27; ++a) {
                                auto [x, y, z] = digit(a);
                                int& node = ids[id({2 * i + x, 2 * j + y, 2 * k + z}, fine)];
                                if (node < 0) {
                                    node = int(result.points.size());
                                    Vec p, local {0.5 * x, 0.5 * y, 0.5 * z};
                                    Index base {i, j, k};
                                    for (int d = 0; d < 3; ++d) {
                                        if (model.vertices.empty()) {
                                            const auto& axis = model.axes[d];
                                            p[d] = lerp(axis[base[d]], axis[base[d] + 1], local[d]);
                                        }
                                        else {
                                            array<double, 8> values;
                                            for (int b = 0; b < 8; ++b)
                                                values[b] = model.vertices[id({i + b % 2, j + b / 2 % 2, k + b / 4}, n)][d];
                                            p[d] = interpolate(values, local);
                                        }
                                    }
                                    result.points.push_back(p);
                                    result.temperature.push_back(interpolate(t, local));
                                }
                                e.nodes[a] = node;
                            }
                            colors[i % 2 + 2 * (j % 2) + 4 * (k % 2)].push_back(int(result.elements.size()));
                            result.elements.push_back(e);
                        }
                for (int i : ids)
                    if (i >= 0)
                        order.push_back(i);
                if (result.elements.empty())
                    throw invalid_argument("Empty mesh");
                for (int q = 0; q < 27; ++q)
                    gradients[q] = rule[q].gradient;
                data.resize(result.elements.size());
                rhs.resize(result.points.size());
                active.resize(rhs.size());
                for (size_t k = 0; k < data.size(); ++k)
                    assemble(k, model);
                for (size_t i = 0; i < rhs.size(); ++i) {
                    Vec u = model.prescribed(result.points[i]);
                    for (int j = 0; j < 3; ++j) {
                        if (isnan(u[j])) {
                            active[i][j] = true;
                            u[j] = 0;
                            ++result.free_dofs;
                        }
                        else {
                            if (!isfinite(u[j]))
                                throw invalid_argument("Invalid prescribed displacement");
                        }
                    }
                    result.displacement.push_back(u);
                }
            }

            void assemble(size_t k, const Model& model)
            {
                const auto& e = result.elements[k];
                const auto& law = model.materials.at(e.region);
                auto h = size_of(result, e);
                auto& cell = data[k];
                if (!model.vertices.empty())
                    cell.maps = make_unique<array<Jacobian, 27>>();
                cell.inv = cell.maps ? Vec {1, 1, 1} : Vec {1 / h[0], 1 / h[1], 1 / h[2]};
                array<double, 8> t;
                for (int a = 0; a < 8; ++a)
                    t[a] = result.temperature[e.nodes[detail::corners[a]]];
                Local load {};
                for (int q = 0; q < 27; ++q) {
                    Vec p;
                    for (int d = 0; d < 3; ++d)
                        p[d] = 0.5 + sqrt(0.15) * (digit(q)[d] - 1);
                    double temp = interpolate(t, p);
                    auto& c = data[k].weighted[q];
                    c = law.stiffness(temp);
                    validate_stiffness(c);
                    double det = h[0] * h[1] * h[2];
                    auto g = rule[q].gradient;
                    if (cell.maps) {
                        auto& map = (*cell.maps)[q];
                        map = inverse_map(result, e, g, det);
                        transform_gradients(g, map);
                    }
                    for (auto& row : c)
                        for (double& v : row)
                            v *= cell.maps ? rule[q].weight * det : rule[q].weight * h[0] * h[1] * h[2];
                    scatter_stress(load, g, multiply(c, law.thermal_strain(temp)), cell.inv);
                }
                for (int a = 0; a < 27; ++a)
                    for (int j = 0; j < 3; ++j)
                        rhs[e.nodes[a]][j] += load[a][j];
            }

            void apply(const Field& u, Field& out) const { Kernel::apply(result, colors, u, out); }
        };
        double dot(const Field& a, const Field& b)
        {
            double sum = 0;
            for (size_t i = 0; i < a.size(); ++i)
                for (int j = 0; j < 3; ++j)
                    sum += a[i][j] * b[i][j];
            return sum;
        }
    } // namespace

    Result solve(const Model& model, double tolerance, int limit, int coarsest_dofs)
    {
        if (!(tolerance > 0 && tolerance < 1) || limit < 1)
            throw invalid_argument("Invalid PCG controls");
        auto start = Clock::now();
        System sys;
        sys.setup(model);
        auto& result = sys.result;
        auto& u = result.displacement;
        detail::Preconditioner preconditioner(
            result.points, sys.order, result.elements, sys.active,
            [&](const Field& x, Field& y) { sys.Kernel::apply(result, sys.colors, x, y); },
            [&](const detail::Emit& f) { sys.fine_blocks(result, sys.colors, f); },
            [&](const detail::Q1Emit& f) { sys.q1_blocks(result, sys.colors, f); }, coarsest_dofs);
        result.hierarchy = preconditioner.hierarchy();
        auto ready = Clock::now();
        result.setup_seconds = chrono::duration<double>(ready - start).count();
        Field r(u.size()), p(u.size()), ap(u.size()), z(u.size());
        auto residual = [&] {
            sys.apply(u, ap);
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
            sys.apply(p, ap);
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
        result.solve_seconds = chrono::duration<double>(Clock::now() - ready).count();
        return std::move(result);
    }

    array<Voigt, 27> stress(const Model& model, const Result& r, const Element& e)
    {
        static const auto nodal = basis(false);
        const auto& mat = model.materials[e.region];
        auto h = size_of(r, e);
        Local u;
        for (int a = 0; a < 27; ++a)
            u[a] = r.displacement[e.nodes[a]];
        array<Voigt, 27> s;
        for (int a = 0; a < 27; ++a) {
            double t = r.temperature[e.nodes[a]];
            auto g = nodal[a].gradient;
            double det;
            if (!model.vertices.empty()) {
                transform_gradients(g, inverse_map(r, e, g, det));
                h = {1, 1, 1};
            }
            auto v = Kernel::strain(u, g, {1 / h[0], 1 / h[1], 1 / h[2]});
            auto th = mat.thermal_strain(t);
            for (int j = 0; j < 6; ++j)
                v[j] -= th[j];
            s[a] = Kernel::multiply(mat.stiffness(t), v);
        }
        return s;
    }
} // namespace thermo
