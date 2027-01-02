#include "element.hpp"
#include "multigrid.hpp"
#include "pcg.hpp"
#include "statistics.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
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

    template <int P> struct Elasticity {
        using Result = thermo::Result<P>;
        using Element = thermo::Element<P>;
        using Field = vector<Vec>;
        using Clock = chrono::steady_clock;
        using Local = typename Hex<P>::Local;
        using Basis = typename Hex<P>::Basis;
        static constexpr int N = node_count<P>;
        static Index digit(int k) { return Hex<P>::digit(k); }
        static int id(Index i, Index n) { return i[0] + n[0] * (i[1] + n[1] * i[2]); }
        static double interpolate(const array<double, 8>& t, Vec x)
        {
            auto face = [&](int i) { return lerp(lerp(t[i], t[i + 1], x[0]), lerp(t[i + 2], t[i + 3], x[0]), x[1]); };
            return lerp(face(0), face(4), x[2]);
        }

        static Vec size_of(const Result& r, const Element& e)
        {
            Vec h;
            for (int d = 0; d < 3; ++d)
                h[d] = r.points[e.nodes[N - 1]][d] - r.points[e.nodes[0]][d];
            return h;
        }

        using Jacobian = Eigen::Matrix3d;
        static Jacobian inverse_map(const Result& r, const Element& e, const Local& g, double& det)
        {
            Jacobian j = Jacobian::Zero();
            Eigen::Map<const Eigen::Vector3d> origin(r.points[e.nodes[0]].data());
            for (int a = 0; a < N; ++a) {
                Eigen::Map<const Eigen::Vector3d> point(r.points[e.nodes[a]].data());
                j.noalias() += (point - origin) * Eigen::Map<const Eigen::RowVector3d>(g[a].data());
            }
            det = j.determinant();
            if (!(det > 0 && isfinite(det)))
                throw invalid_argument("Nonpositive or invalid element Jacobian");
            return j.inverse().transpose();
        }

        template <size_t Count> static void transform_gradients(array<Vec, Count>& g, const Jacobian& map)
        {
            for (auto& a : g) {
                Eigen::Map<Eigen::Vector3d> v(a.data());
                v = map * v;
            }
        }

        struct Kernel {
            static constexpr int voigt_index[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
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
                for (int a = 0; a < N; ++a)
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
                for (int a = 0; a < N; ++a)
                    for (int i = 0; i < 3; ++i)
                        f[a][i] += rows[i][0] * g[a][0] + rows[i][1] * g[a][1] + rows[i][2] * g[a][2];
            }

            // Symmetry is checked before packing. Keep all normal/shear couplings in double precision.
            struct Tensor {
                array<double, 21> lower;
                void store(const Matrix& c)
                {
                    int k = 0;
                    for (int i = 0; i < 6; ++i)
                        for (int j = 0; j <= i; ++j)
                            lower[k++] = c[i][j];
                }
                Eigen::Matrix<double, 6, 6> dense() const
                {
                    Eigen::Matrix<double, 6, 6> c;
                    int k = 0;
                    for (int i = 0; i < 6; ++i)
                        for (int j = 0; j <= i; ++j)
                            c(i, j) = c(j, i) = lower[k++];
                    return c;
                }
                Voigt apply(const Voigt& x) const
                {
                    Voigt y {};
                    int k = 0;
                    for (int i = 0; i < 6; ++i) {
                        for (int j = 0; j < i; ++j) {
                            y[i] += lower[k] * x[j];
                            y[j] += lower[k++] * x[i];
                        }
                        y[i] += lower[k++] * x[i];
                    }
                    return y;
                }
            };

            struct Cell {
                Vec inv;
                array<Tensor, N> weighted;
                unique_ptr<array<Jacobian, N>> maps;
            };

            vector<Cell> data;
            detail::FreeMask active;
            array<Local, N> gradients;
            // Apply a 1D operator to all component lines of the tensor grid.
            template <int stride> static void lines(const Local& x, Local& y, const Eigen::Matrix3d& m)
            {
                for (int base = 0; base < 27; base += 3 * stride)
                    for (int i = base; i < base + stride; ++i)
                        for (int j = 0; j < 3; ++j)
                            for (int d = 0; d < 3; ++d)
                                y[i + j * stride][d]
                                    = m(j, 0) * x[i][d] + m(j, 1) * x[i + stride][d] + m(j, 2) * x[i + 2 * stride][d];
            }
            static void apply_cartesian_q2(const Cell& cell, const Local& u, Local& f)
            {
                // Interpolate once, then differentiate the quadratic through the three Gauss values.
                const double h = sqrt(.15);
                Eigen::Matrix3d b, d;
                b << 2 * h * h + h, 1 - 4 * h * h, 2 * h * h - h, 0, 1, 0, 2 * h * h - h, 1 - 4 * h * h, 2 * h * h + h;
                d << -3, 4, -1, -1, 0, 1, 1, -4, 3;
                d /= 2 * h;
                Local a, v, x, y, z;
                lines<1>(u, a, b);
                lines<3>(a, v, b);
                lines<9>(v, a, b);
                lines<1>(a, x, cell.inv[0] * d);
                lines<3>(a, y, cell.inv[1] * d);
                lines<9>(a, z, cell.inv[2] * d);
                for (int q = 0; q < N; ++q) {
                    auto [xx, yy, zz, yz, xz, xy] = cell.weighted[q].apply(
                        {x[q][0], y[q][1], z[q][2], z[q][1] + y[q][2], z[q][0] + x[q][2], y[q][0] + x[q][1]});
                    x[q] = {xx, xy, xz};
                    y[q] = {xy, yy, yz};
                    z[q] = {xz, yz, zz};
                }
                lines<1>(x, a, cell.inv[0] * d.transpose());
                lines<3>(y, v, cell.inv[1] * d.transpose());
                lines<9>(z, f, cell.inv[2] * d.transpose());
                for (int q = 0; q < N; ++q)
                    for (int j = 0; j < 3; ++j)
                        a[q][j] += v[q][j] + f[q][j];
                lines<9>(a, v, b.transpose());
                lines<3>(v, a, b.transpose());
                lines<1>(a, f, b.transpose());
            }
            void apply_cell(const Cell& cell, const Local& local, Local& f) const
            {
                if constexpr (P == 2)
                    if (!cell.maps)
                        return apply_cartesian_q2(cell, local, f);
                Local mapped;
                for (int q = 0; q < N; ++q) {
                    if (cell.maps) {
                        mapped = gradients[q];
                        transform_gradients(mapped, (*cell.maps)[q]);
                    }
                    const auto& g = cell.maps ? mapped : gradients[q];
                    auto s = cell.weighted[q].apply(strain(local, g, cell.inv));
                    scatter_stress(f, g, s, cell.inv);
                }
            }
            // Exact Q1 Galerkin integrals on the original element Gauss rule and constitutive data.
            // The local 24x24 work array is only a per-thread quadrature accumulator, never stored across cells.
            void q1_blocks(const Result& result, const array<vector<int>, 8>& colors, const detail::Q1Emit& emit) const
            {
                array<array<Vec, 8>, N> ref;
                const auto rule = Hex<P>::basis(true);
                for (int q = 0; q < N; ++q) {
                    const Vec x = rule[q].position;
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
                                ids[a] = e.nodes[P == 1 ? a : detail::corners[a]];
                            Eigen::Matrix<double, 24, 24> local = Eigen::Matrix<double, 24, 24>::Zero();
                            Eigen::Matrix<double, 6, 24> b;
                            for (int q = 0; q < N; ++q) {
                                auto grad = ref[q];
                                if (cell.maps)
                                    transform_gradients(grad, (*cell.maps)[q]);
                                b.setZero();
                                for (int a = 0; a < 8; ++a)
                                    for (int i = 0; i < 3; ++i)
                                        for (int j = 0; j < 3; ++j)
                                            b(voigt_index[i][j], 3 * a + i) = grad[a][j] * cell.inv[j];
                                auto c = cell.weighted[q].dense();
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
            // Same-color cells share no nodes. Accumulate only the diagonal blocks.
            void fine_blocks(const Result& result, const array<vector<int>, 8>& colors, const detail::Emit& emit) const
            {
                for (const auto& group : colors) {
#pragma omp parallel for schedule(static)
                    for (int k0 = 0; k0 < int(group.size()); ++k0) {
                        int k = group[k0];
                        const auto& cell = data[k];
                        const auto& nodes = result.elements[k].nodes;
                        array<Local, N> mapped;
                        if (cell.maps) {
                            mapped = gradients;
                            for (int q = 0; q < N; ++q)
                                transform_gradients(mapped[q], (*cell.maps)[q]);
                        }
                        const auto& physical = cell.maps ? mapped : gradients;
                        // For each pair of displacement components, B_a^T C B_a
                        // is a quadratic form in the three derivatives of shape function a.
                        array<array<Vec, 3>, N> blocks {};
                        for (int q = 0; q < N; ++q) {
                            const auto c = cell.weighted[q].dense();
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j <= i; ++j) {
                                    auto coeff = [&](int r, int s) {
                                        return c(voigt_index[i][r], voigt_index[j][s]) * cell.inv[r] * cell.inv[s];
                                    };
                                    const double xx = coeff(0, 0), yy = coeff(1, 1), zz = coeff(2, 2),
                                                 xy = coeff(0, 1) + coeff(1, 0), xz = coeff(0, 2) + coeff(2, 0),
                                                 yz = coeff(1, 2) + coeff(2, 1);
                                    for (int a = 0; a < N; ++a) {
                                        const auto [x, y, z] = physical[q][a];
                                        blocks[a][i][j]
                                            += x * (xx * x + xy * y + xz * z) + y * (yy * y + yz * z) + zz * z * z;
                                    }
                                }
                        }
                        for (int a = 0; a < N; ++a) {
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < i; ++j)
                                    blocks[a][j][i] = blocks[a][i][j];
                            emit(nodes[a], blocks[a]);
                        }
                    }
                }
            }
            void apply(const Result& result, const array<vector<int>, 8>& colors, const Field& u, Field& out) const
            {
                fill(out.begin(), out.end(), Vec {});
                // Same-color cells have disjoint nodes, so scatter needs no atomics.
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
                            for (int a = 0; a < N; ++a) {
                                local[a] = u[nodes[a]];
                                nonzero |= local[a] != Vec {};
                            }
                            if (!nonzero)
                                continue;
                            apply_cell(cell, local, f);
                            for (int a = 0; a < N; ++a)
                                for (int j = 0; j < 3; ++j)
                                    out[nodes[a]][j] += f[a][j];
                        }
                    }
                }
            }
        };

        struct System : Kernel {
            using Kernel::active;
            using Kernel::data;
            using Kernel::gradients;
            using Kernel::multiply;
            using Kernel::scatter_stress;
            Result result;
            Field rhs;
            Index fine;
            vector<int> order;

            array<vector<int>, 8> colors;
            const array<Basis, N> rule = Hex<P>::basis(true);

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
                    fine[d] = P * (n[d] - 1) + 1;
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
                            for (int a = 0; a < N; ++a) {
                                auto [x, y, z] = digit(a);
                                int& node = ids[id({P * i + x, P * j + y, P * k + z}, fine)];
                                if (node < 0) {
                                    node = int(result.points.size());
                                    Vec p, local {double(x) / P, double(y) / P, double(z) / P};
                                    Index base {i, j, k};
                                    for (int d = 0; d < 3; ++d) {
                                        if (model.vertices.empty()) {
                                            const auto& axis = model.axes[d];
                                            p[d] = lerp(axis[base[d]], axis[base[d] + 1], local[d]);
                                        }
                                        else {
                                            array<double, 8> values;
                                            for (int b = 0; b < 8; ++b)
                                                values[b]
                                                    = model.vertices[id({i + b % 2, j + b / 2 % 2, k + b / 4}, n)][d];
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
                for (int q = 0; q < N; ++q)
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
                    cell.maps = make_unique<array<Jacobian, N>>();
                cell.inv = cell.maps ? Vec {1, 1, 1} : Vec {1 / h[0], 1 / h[1], 1 / h[2]};
                array<double, 8> t;
                for (int a = 0; a < 8; ++a)
                    t[a] = result.temperature[e.nodes[P == 1 ? a : detail::corners[a]]];
                Local load {};
                for (int q = 0; q < N; ++q) {
                    double temp = interpolate(t, rule[q].position);
                    auto c = law.stiffness(temp);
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
                    cell.weighted[q].store(c);
                    scatter_stress(load, g, multiply(c, law.thermal_strain(temp)), cell.inv);
                }
                for (int a = 0; a < N; ++a)
                    for (int j = 0; j < 3; ++j)
                        rhs[e.nodes[a]][j] += load[a][j];
            }

            const detail::Aggregation* assembled = nullptr;

            void apply(const Field& u, Field& out) const
            {
                if (assembled)
                    assembled->multiply(u, out);
                else
                    Kernel::apply(result, colors, u, out);
            }
        };
        static Result solve(const Model& model, double tolerance, int limit, int coarsest_dofs)
        {
            if (!(tolerance > 0 && tolerance < 1) || limit < 1 || coarsest_dofs < 1)
                throw invalid_argument("Invalid PCG controls");
            auto start = Clock::now();
            System sys;
            sys.setup(model);
            auto& result = sys.result;
            auto& u = result.displacement;
            // The assembled Q1 matrix contains only free rows and columns.
            // Move K_fc u_c to the RHS while the full quadrature operator is available.
            if constexpr (P == 1) {
                if (any_of(u.begin(), u.end(), [](Vec v) { return v != Vec {}; })) {
                    Field lift(u.size());
                    sys.apply(u, lift);
                    for (size_t i = 0; i < u.size(); ++i)
                        for (int j = 0; j < 3; ++j)
                            sys.rhs[i][j] -= lift[i][j];
                }
            }
            detail::Q1Blocks integrate = [&](const detail::Q1Emit& f) {
                sys.q1_blocks(result, sys.colors, f);
                if constexpr (P == 1)
                    decltype(sys.data)().swap(sys.data);
            };
            auto preconditioner = [&] {
                if constexpr (P == 1)
                    return detail::Aggregation(result.points, sys.active, integrate, coarsest_dofs);
                else
                    return detail::Preconditioner(
                        result.points, sys.order, result.elements, sys.active,
                        [&](const Field& x, Field& y) { sys.apply(x, y); },
                        [&](const detail::Emit& f) { sys.fine_blocks(result, sys.colors, f); }, integrate,
                        coarsest_dofs);
            }();

            if constexpr (P == 1)
                sys.assembled = &preconditioner;
            auto ready = Clock::now();
            result.setup_seconds = chrono::duration<double>(ready - start).count();
            detail::pcg(sys, preconditioner, u, result, tolerance, limit);
            result.solve_seconds = chrono::duration<double>(Clock::now() - ready).count();
            result.hierarchy = preconditioner.hierarchy();
            result.hierarchy.front().dofs = result.free_dofs;
            result.hierarchy.front().operator_nnz = detail::structural_nnz(result, sys.active);
            return std::move(result);
        }

        static array<Voigt, N> stress(const Model& model, const Result& r, const Element& e)
        {
            static const auto nodal = Hex<P>::basis(false);
            const auto& mat = model.materials[e.region];
            auto h = size_of(r, e);
            Local u;
            for (int a = 0; a < N; ++a)
                u[a] = r.displacement[e.nodes[a]];
            array<Voigt, N> s;
            for (int a = 0; a < N; ++a) {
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
    };
    template <int P> Result<P> solve(const Model& m, double tol, int limit, int coarse)
    {
        return Elasticity<P>::solve(m, tol, limit, coarse);
    }
    template <int P> array<Voigt, node_count<P>> stress(const Model& m, const Result<P>& r, const Element<P>& e)
    {
        return Elasticity<P>::stress(m, r, e);
    }
    template Result<1> solve<1>(const Model&, double, int, int);
    template array<Voigt, 8> stress<1>(const Model&, const Result<1>&, const Element<1>&);
    template Result<2> solve<2>(const Model&, double, int, int);
    template array<Voigt, 27> stress<2>(const Model&, const Result<2>&, const Element<2>&);
}
