#include "thermo.hpp"
#include "preconditioner.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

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
        Voigt strain = alpha;
        for (auto& x : strain)
            x *= t;
        return strain;
    }
    namespace {
        template <int degree> struct Hex {
            static constexpr int width = degree + 1;
            static constexpr int nodes = width * width * width;
            static constexpr auto corners = degree == 1 ? detail::linear_corners : detail::corners;
            using Local = array<Vec, nodes>;
            using Field = vector<Vec>;

            static int id(Index i, Index n) { return i[0] + n[0] * (i[1] + n[1] * i[2]); }
            static Index digit(int k) { return {k % width, k / width % width, k / (width * width)}; }

            struct Basis {
                Local gradient;
                Vec position;
                double weight;
            };

            // Reference cell [0,1]^3. The same basis serves integration and stress recovery.
            static array<Basis, nodes> basis(bool gauss)
            {
                double h = gauss ? sqrt(0.15) : 0.5;
                Vec x {0.5 - h, 0.5, 0.5 + h}, w {5. / 18, 4. / 9, 5. / 18};
                if constexpr (degree == 1) {
                    h = gauss ? sqrt(1. / 12) : 0.5;
                    x = {0.5 - h, 0.5 + h, 0};
                    w = {0.5, 0.5, 0};
                }
                array<Basis, nodes> result;
                for (int q = 0; q < nodes; ++q) {
                    auto [i, j, k] = digit(q);
                    result[q].position = {x[i], x[j], x[k]};
                    result[q].weight = w[i] * w[j] * w[k];
                    for (int a = 0; a < nodes; ++a) {
                        Vec f, d;
                        for (int r = 0; r < 3; ++r) {
                            double s = x[digit(q)[r]];
                            int m = digit(a)[r];
                            if constexpr (degree == 1) {
                                f[r] = m ? s : 1 - s;
                                d[r] = m ? 1. : -1.;
                            }
                            else {
                                f[r] = Vec {(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)}[m];
                                d[r] = Vec {4 * s - 3, 4 - 8 * s, 4 * s - 1}[m];
                            }
                        }
                        result[q].gradient[a] = {d[0] * f[1] * f[2], f[0] * d[1] * f[2], f[0] * f[1] * d[2]};
                    }
                }
                return result;
            }

            static double interpolate(const array<double, 8>& t, Vec x)
            {
                auto face
                    = [&](int i) { return lerp(lerp(t[i], t[i + 1], x[0]), lerp(t[i + 2], t[i + 3], x[0]), x[1]); };
                return lerp(face(0), face(4), x[2]);
            }

            static Vec size_of(const Result& r, const Element& e)
            {
                Vec h;
                for (int d = 0; d < 3; ++d)
                    h[d] = r.points[e.nodes[nodes - 1]][d] - r.points[e.nodes[0]][d];
                return h;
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
                    for (int a = 0; a < nodes; ++a)
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j)
                                du[i][j] += u[a][i] * g[a][j];
                    for (auto& row : du)
                        for (int j = 0; j < 3; ++j)
                            row[j] *= inv[j];
                    return {
                        du[0][0], du[1][1], du[2][2], du[1][2] + du[2][1], du[0][2] + du[2][0], du[0][1] + du[1][0]};
                }

                static void scatter_stress(Local& f, const Local& g, Voigt s, Vec inv)
                {
                    const auto [xx, yy, zz, yz, xz, xy] = s;
                    array<Vec, 3> rows {{{xx, xy, xz}, {xy, yy, yz}, {xz, yz, zz}}};
                    for (auto& row : rows)
                        for (int j = 0; j < 3; ++j)
                            row[j] *= inv[j];
                    for (int a = 0; a < nodes; ++a)
                        for (int i = 0; i < 3; ++i)
                            f[a][i] += rows[i][0] * g[a][0] + rows[i][1] * g[a][1] + rows[i][2] * g[a][2];
                }

                struct Cell {
                    Vec inv;
                    Matrix volume_scaled_stiffness;
                };
                const array<Basis, nodes> rule = basis(true);
                Voigt integrate(const Cell& cell, int q, const Voigt& strain) const
                {
                    auto s = multiply(cell.volume_scaled_stiffness, strain);
                    for (auto& x : s)
                        x *= rule[q].weight;
                    return s;
                }
                vector<Cell> data;
                detail::FreeMask active;
                void apply_cell(const Cell& cell, const Local& local, Local& f) const
                {
                    for (int q = 0; q < nodes; ++q) {
                        const auto& g = rule[q].gradient;
                        auto s = integrate(cell, q, strain(local, g, cell.inv));
                        scatter_stress(f, g, s, cell.inv);
                    }
                }
                // Integrate the vertex operator on the selected rule. For Q2 this gives the Galerkin projection.
                // The local 24x24 work array is only a per-thread quadrature accumulator, never stored across cells.
                void q1_blocks(
                    const Result& result, const array<vector<int>, 8>& colors, const detail::Q1Emit& emit) const
                {
                    constexpr int v[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
                    array<array<Vec, 8>, nodes> ref;
                    for (int q = 0; q < nodes; ++q) {
                        const Vec& x = rule[q].position;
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
                                    ids[a] = e.nodes[corners[a]];
                                Eigen::Matrix<double, 24, 24> local = Eigen::Matrix<double, 24, 24>::Zero();
                                Eigen::Matrix<double, 6, 24> b;
                                for (int q = 0; q < nodes; ++q) {
                                    auto grad = ref[q];
                                    b.setZero();
                                    for (int a = 0; a < 8; ++a)
                                        for (int i = 0; i < 3; ++i)
                                            for (int j = 0; j < 3; ++j)
                                                b(v[i][j], 3 * a + i) = grad[a][j] * cell.inv[j];
                                    Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> c(
                                        cell.volume_scaled_stiffness[0].data());
                                    Eigen::Matrix<double, 6, 24> cb = rule[q].weight * c * b;
                                    local.noalias() += b.transpose() * cb;
                                }
                                for (int i = 0; i < 8; ++i)
                                    for (int j = 0; j <= i; ++j) {
                                        array<Vec, 3> block;
                                        for (int a = 0; a < 3; ++a)
                                            for (int col = 0; col < 3; ++col)
                                                block[a][col] = .5
                                                    * (local(3 * i + a, 3 * j + col) + local(3 * j + col, 3 * i + a));
                                        emit(ids[i], ids[j], block);
                                    }
                            }
                        }
                    }
                }
                // Exact row of the element stiffness. The eight block columns are temporary.
                // The Cartesian map is affine and C is constant within an app cell: derivative
                // products separate into one-dimensional Q1 moments (mass, mixed or gradient).
                void q1_row(int k, int a, detail::ElementRow& out) const
                {
                    constexpr int voigt[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
                    using Moments = array<array<array<double, 9>, 8>, 8>;
                    static constexpr Moments moments = [] {
                        Moments m {};
                        for (int i = 0; i < 8; ++i)
                            for (int j = 0; j < 8; ++j)
                                for (int p = 0; p < 3; ++p)
                                    for (int q = 0; q < 3; ++q) {
                                        double v = 1.;
                                        for (int d = 0; d < 3; ++d) {
                                            int x = (i >> d) & 1, y = (j >> d) & 1;
                                            if (d == p && d == q)
                                                v *= (2 * x - 1) * (2 * y - 1);
                                            else if (d == p)
                                                v *= (2 * x - 1) * .5;
                                            else if (d == q)
                                                v *= (2 * y - 1) * .5;
                                            else
                                                v *= (1. + (x == y)) / 6.;
                                        }
                                        m[i][j][3 * p + q] = v;
                                    }
                        return m;
                    }();
                    const auto& cell = data[k];
                    out = {};
                    for (int p = 0; p < 3; ++p)
                        for (int q = 0; q < 3; ++q) {
                            const double scale = cell.inv[p] * cell.inv[q];
                            for (int b = 0; b < 8; ++b) {
                                const double m = scale * moments[a][b][3 * p + q];
                                for (int i = 0; i < 3; ++i)
                                    for (int j = 0; j < 3; ++j)
                                        out[b][i][j] += m * cell.volume_scaled_stiffness[voigt[p][i]][voigt[q][j]];
                            }
                        }
                }
                // Same-color cells share no nodes. Accumulate only the diagonal blocks.
                void fine_blocks(
                    const Result& result, const array<vector<int>, 8>& colors, const detail::Emit& emit) const
                {
                    for (const auto& group : colors) {
#pragma omp parallel for schedule(static)
                        for (int k0 = 0; k0 < int(group.size()); ++k0) {
                            int k = group[k0];
                            const auto& cell = data[k];
                            const auto& connectivity = result.elements[k].nodes;
                            for (int a = 0; a < nodes; ++a) {
                                std::array<Vec, 3> block {};
                                for (int component = 0; component < 3; ++component) {
                                    for (int q = 0; q < nodes; ++q) {
                                        const auto& g = rule[q].gradient;
                                        double x = g[a][0] * cell.inv[0], y = g[a][1] * cell.inv[1],
                                               z = g[a][2] * cell.inv[2];
                                        Voigt v = component == 0 ? Voigt {x, 0, 0, 0, z, y}
                                            : component == 1     ? Voigt {0, y, 0, z, 0, x}
                                                                 : Voigt {0, 0, z, y, x, 0};
                                        auto [xx, yy, zz, yz, xz, xy] = integrate(cell, q, v);
                                        block[0][component] += xx * x + xy * y + xz * z;
                                        block[1][component] += xy * x + yy * y + yz * z;
                                        block[2][component] += xz * x + yz * y + zz * z;
                                    }
                                }
                                emit(connectivity[a], block);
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
                                const auto& connectivity = result.elements[k].nodes;
                                Local local, f {};
                                bool nonzero = false;
                                for (int a = 0; a < nodes; ++a) {
                                    local[a] = u[connectivity[a]];
                                    nonzero |= local[a] != Vec {};
                                }
                                if (!nonzero)
                                    continue;
                                apply_cell(cell, local, f);
                                for (int a = 0; a < nodes; ++a)
                                    for (int j = 0; j < 3; ++j)
                                        out[connectivity[a]][j] += f[a][j];
                            }
                        }
                    }
                }
            };

            struct System : Kernel {
                using Kernel::active;
                using Kernel::data;
                using Kernel::integrate;
                using Kernel::rule;
                using Kernel::scatter_stress;
                using Cell = typename Kernel::Cell;
                Result result;
                Field rhs;
                Index fine;
                vector<int> order;

                Field prescribed;
                Vec translation {};
                array<vector<int>, 8> colors;

                void setup(const Model& model, const mhs::model::ConformalMesh& mesh)
                {
                    for (const auto& mat : model.materials)
                        validate_stiffness(mat.stiffness);
                    size_t capacity = 1;
                    for (int d = 0; d < 3; ++d) {
                        if (mesh.extent(d) > (numeric_limits<int>::max() - 1) / degree
                            || capacity > size_t(numeric_limits<int>::max()) / (degree * mesh.extent(d) + 1))
                            throw length_error("FEM grid exceeds index range");
                        fine[d] = int(degree * mesh.extent(d) + 1);
                        capacity *= fine[d];
                    }
                    vector<int> ids(capacity, -1);
                    for (size_t cell = 0; cell < mesh.cell_count(); ++cell) {
                        if (model.region[cell] < 0)
                            continue;
                        auto base = mesh.cell_coords(cell);
                        Element e {{}, model.region[cell], cell};
                        for (int a = 0; a < nodes; ++a) {
                            auto local = digit(a);
                            Index index;
                            Vec point;
                            for (int d = 0; d < 3; ++d) {
                                index[d] = degree * int(base[d]) + local[d];
                                const auto& axis = mesh.vertices[d];
                                point[d] = lerp(axis[base[d]], axis[base[d] + 1], double(local[d]) / degree);
                            }
                            int& node = ids[id(index, fine)];
                            if (node < 0) {
                                node = int(result.points.size());
                                result.points.push_back(point);
                            }
                            e.nodes[a] = node;
                        }
                        // Cells within one parity class never share a node.
                        auto [i, j, k] = base;
                        colors[i % 2 + 2 * (j % 2) + 4 * (k % 2)].push_back(int(result.elements.size()));
                        result.elements.push_back(e);
                        auto h = size_of(result, e);
                        Cell entry {{1 / h[0], 1 / h[1], 1 / h[2]}, model.materials[e.region].stiffness};
                        for (auto& row : entry.volume_scaled_stiffness)
                            for (auto& x : row)
                                x *= h[0] * h[1] * h[2];
                        data.push_back(entry);
                    }
                    if (result.elements.empty())
                        throw invalid_argument("No solid cells");
                    for (int i : ids)
                        if (i >= 0)
                            order.push_back(i);
                    prescribed.resize(order.size());
                    active.resize(order.size(), {true, true, true});
                    result.temperature.resize(order.size());
                    for (const auto& fix : model.constraints)
                        constrain(fix, mesh);
                    check_supports(mesh);

                    // Solve relative to any common prescribed translation. This avoids
                    // a spurious stress residual when a frame is pure translation.
                    for (int d = 0; d < 3; ++d) {
                        optional<double> value;
                        for (const auto& fix : model.constraints) {
                            if (!fix.displacement[d])
                                continue;
                            if (value && *value != *fix.displacement[d]) {
                                value.reset();
                                break;
                            }
                            value = fix.displacement[d];
                        }
                        if (!value || *value == 0)
                            continue;
                        translation[d] = *value;
                        for (auto& u : prescribed)
                            u[d] = 0;
                    }
                }

                // A free translation or rotation can survive an apparently successful
                // factorization, especially for the zero load at the first snapshot.
                void check_supports(const mhs::model::ConformalMesh& mesh) const
                {
                    vector<int> remaining(mesh.cell_count(), -1);
                    for (size_t k = 0; k < result.elements.size(); ++k)
                        remaining[result.elements[k].cell] = int(k);
                    for (const auto& seed : result.elements) {
                        if (remaining[seed.cell] < 0)
                            continue;
                        vector<int> stack {exchange(remaining[seed.cell], -1)};
                        const auto& origin = result.points[seed.nodes[0]];
                        Eigen::Matrix<double, 6, 6> gram = Eigen::Matrix<double, 6, 6>::Zero();
                        while (!stack.empty()) {
                            const auto& e = result.elements[stack.back()];
                            stack.pop_back();
                            for (int d = 0; d < 3; ++d)
                                for (int sign : {-1, 1}) {
                                    auto next = mesh.neighbor(e.cell, d, sign);
                                    if (next != mhs::core::invalid_id && remaining[next] >= 0)
                                        stack.push_back(exchange(remaining[next], -1));
                                }
                            // Rigid motions are affine, so face corners suffice.
                            for (int a : corners) {
                                int node = e.nodes[a];
                                auto [x, y, z] = result.points[node];
                                x -= origin[0];
                                y -= origin[1];
                                z -= origin[2];
                                Eigen::Matrix<double, 3, 6> rigid;
                                rigid << 1, 0, 0, 0, z, -y, 0, 1, 0, -z, 0, x, 0, 0, 1, y, -x, 0;
                                for (int d = 0; d < 3; ++d)
                                    if (!active[node][d])
                                        gram.noalias() += rigid.row(d).transpose() * rigid.row(d);
                            }
                        }
                        // Normalize translation and rotation columns separately (SI units).
                        auto norms = gram.diagonal().cwiseSqrt().eval();
                        if (norms.minCoeff() == 0
                            || (norms.cwiseInverse().asDiagonal() * gram * norms.cwiseInverse().asDiagonal())
                                    .eval()
                                    .fullPivLu()
                                    .rank()
                                != 6)
                            throw invalid_argument(
                                "Displacement constraints leave a rigid motion on a solid component");
                    }
                }

                void constrain(const Fix& fix, const mhs::model::ConformalMesh& mesh)
                {
                    int axis = 0;
                    while (fix.lower[axis] != fix.upper[axis])
                        ++axis;
                    bool matched = false;
                    for (const auto& e : result.elements) {
                        auto base = mesh.cell_coords(e.cell);
                        bool inside = true;
                        for (int d = 0; d < 3; ++d)
                            if (d != axis && (int(base[d]) < fix.lower[d] || int(base[d]) >= fix.upper[d]))
                                inside = false;
                        int side = fix.lower[axis] - int(base[axis]);
                        if (!inside || side < 0 || side > 1)
                            continue;
                        matched = true;
                        for (int a = 0; a < nodes; ++a) {
                            if (digit(a)[axis] != degree * side)
                                continue;
                            int node = e.nodes[a];
                            for (int d = 0; d < 3; ++d)
                                if (auto value = fix.displacement[d]) {
                                    if (!active[node][d] && prescribed[node][d] != *value)
                                        throw invalid_argument("Conflicting prescribed displacement");
                                    active[node][d] = false;
                                    prescribed[node][d] = *value;
                                }
                        }
                    }
                    if (!matched)
                        throw invalid_argument("Fix selects no solid face");
                }

                void load(const Model& model, const mhs::model::ConformalMesh& mesh, span<const double> temperature)
                {
                    rhs.assign(order.size(), Vec {});
                    result.displacement = prescribed;
                    for (size_t k = 0; k < data.size(); ++k) {
                        const auto& e = result.elements[k];
                        const auto& law = model.materials[e.region];
                        const auto& cell = data[k];
                        auto [i, j, l] = mesh.cell_coords(e.cell);
                        array<double, 8> t;
                        for (int a = 0; a < 8; ++a) {
                            t[a] = temperature[mesh.vertex_index(i + a % 2, j + a / 2 % 2, l + a / 4)];
                            if (!isfinite(t[a]))
                                throw invalid_argument("Invalid solid vertex temperature");
                        }
                        for (int a = 0; a < nodes; ++a) {
                            auto [x, y, z] = digit(a);
                            result.temperature[e.nodes[a]]
                                = interpolate(t, {double(x) / degree, double(y) / degree, double(z) / degree});
                        }
                        Local load {};
                        for (int q = 0; q < nodes; ++q) {
                            double temp = interpolate(t, rule[q].position);
                            scatter_stress(load, rule[q].gradient,
                                integrate(cell, q, law.thermal_strain(temp - model.reference)), cell.inv);
                        }
                        for (int a = 0; a < nodes; ++a)
                            for (int component = 0; component < 3; ++component)
                                rhs[e.nodes[a]][component] += load[a][component];
                    }
                }
                void apply(const Field& u, Field& out) const { Kernel::apply(result, colors, u, out); }
            };
            static double dot(const Field& a, const Field& b)
            {
                double sum = 0;
                for (size_t i = 0; i < a.size(); ++i)
                    for (int j = 0; j < 3; ++j)
                        sum += a[i][j] * b[i][j];
                return sum;
            }

            static void pcg(System& sys, const detail::Preconditioner& preconditioner)
            {
                constexpr double tolerance = 1e-7;
                constexpr int limit = 10000;
                int iterations = 0;
                auto& u = sys.result.displacement;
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
                    if (++iterations > limit)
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
            }
            static void solve(const Model& model, const mhs::model::ConformalMesh& mesh, size_t count,
                const Temperatures& temperatures, const Output& output)
            {
                System sys;
                sys.setup(model, mesh);
                auto& result = sys.result;
                // The stiffness and constrained hierarchy are invariant across snapshots.
                detail::FineLevel top {[&](const Field& x, Field& y) { sys.apply(x, y); },
                    [&](const detail::Emit& f) { sys.fine_blocks(result, sys.colors, f); }, {}};
                if constexpr (degree == 1)
                    top.linear_row = [&](int k, int a, detail::ElementRow& row) { sys.q1_row(k, a, row); };
                detail::Preconditioner preconditioner(
                    result.points, sys.order, result.elements, sys.active,
                    [&](const detail::Q1Emit& f) { sys.q1_blocks(result, sys.colors, f); }, top);

                for (size_t i = 0; i < count; ++i) {
                    sys.load(model, mesh, temperatures(i));
                    pcg(sys, preconditioner);
                    if (sys.translation != Vec {})
                        for (auto& u : result.displacement)
                            for (int d = 0; d < 3; ++d)
                                u[d] += sys.translation[d];
                    output(i, result);
                }
            }
            static array<Voigt, 27> stress(const Model& model, const Result& r, const Element& e)
            {
                static const auto nodal = basis(false);
                const auto& mat = model.materials[e.region];
                auto h = size_of(r, e);
                Local u;
                for (int a = 0; a < nodes; ++a)
                    u[a] = r.displacement[e.nodes[a]];
                array<Voigt, 27> s {};
                for (int a = 0; a < nodes; ++a) {
                    double t = r.temperature[e.nodes[a]];
                    auto g = nodal[a].gradient;
                    auto v = Kernel::strain(u, g, {1 / h[0], 1 / h[1], 1 / h[2]});
                    auto th = mat.thermal_strain(t - model.reference);
                    for (int j = 0; j < 6; ++j)
                        v[j] -= th[j];
                    s[a] = Kernel::multiply(mat.stiffness, v);
                }
                return s;
            }
        };
    }
    void solve(const Model& model, const mhs::model::ConformalMesh& mesh, size_t count,
        const Temperatures& temperatures, const Output& output)
    {
        auto run = model.order == Order::Linear ? Hex<1>::solve : Hex<2>::solve;
        run(model, mesh, count, temperatures, output);
    }
    array<Voigt, 27> stress(const Model& model, const Result& r, const Element& e)
    {
        return model.order == Order::Linear ? Hex<1>::stress(model, r, e) : Hex<2>::stress(model, r, e);
    }
} // namespace thermo
