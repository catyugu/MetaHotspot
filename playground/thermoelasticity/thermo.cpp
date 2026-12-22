#include "thermo.hpp"
#include "boomer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace thermo {
    using namespace std;

    void Material::validate() const
    {
        if (table.size() < 2 || !(reference >= table.front().temperature && reference <= table.back().temperature))
            throw invalid_argument("Invalid temperature table or reference");
        for (size_t k = 0; k < table.size(); ++k) {
            const auto& [t, c, alpha] = table[k];
            if (!isfinite(t) || (k && t <= table[k - 1].temperature))
                throw invalid_argument("Temperatures must strictly increase");
            Matrix l {};
            for (int i = 0; i < 6; ++i) {
                if (!isfinite(alpha[i]))
                    throw invalid_argument("Invalid expansion coefficient");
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
    }

    Matrix Material::stiffness(double t) const
    {
        if (!(t >= table.front().temperature && t <= table.back().temperature))
            throw out_of_range("Temperature outside material table");
        auto b = lower_bound(
            table.begin() + 1, table.end(), t, [](const Sample& s, double x) { return s.temperature < x; });
        const auto& a = *(b - 1);
        double f = (t - a.temperature) / (b->temperature - a.temperature);
        Matrix c;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                c[i][j] = lerp(a.stiffness[i][j], b->stiffness[i][j], f);
        return c;
    }

    Voigt Material::thermal_strain(double t) const
    {
        if (!(t >= table.front().temperature && t <= table.back().temperature))
            throw out_of_range("Temperature outside material table");
        Voigt strain {};
        for (size_t k = 1; k < table.size(); ++k) {
            const auto& a = table[k - 1];
            const auto& b = table[k];
            double x = max(min(t, reference), a.temperature);
            double y = min(max(t, reference), b.temperature);
            if (x >= y)
                continue;
            // Midpoint integration is exact on each linear CTE segment.
            double f = ((x + y) * 0.5 - a.temperature) / (b.temperature - a.temperature);
            for (int j = 0; j < 6; ++j)
                strain[j] += (t < reference ? x - y : y - x) * lerp(a.alpha[j], b.alpha[j], f);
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

        template <class Scalar> struct Kernel {
            using Vec = array<Scalar, 3>;
            using Voigt = array<Scalar, 6>;
            using Matrix = array<Voigt, 6>;
            using Local = array<Vec, 27>;
            using Field = vector<Vec>;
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
            };

            vector<Cell> data;
            Field diagonal;
            array<Local, 27> gradients;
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
                            for (int a = 0; a < 27; ++a)
                                local[a] = u[nodes[a]];
                            for (int q = 0; q < 27; ++q) {
                                const auto& g = gradients[q];
                                auto s = multiply(cell.weighted[q], strain(local, g, cell.inv));
                                scatter_stress(f, g, s, cell.inv);
                            }
                            for (int a = 0; a < 27; ++a)
                                for (int j = 0; j < 3; ++j)
                                    out[nodes[a]][j] += f[a][j];
                        }
                    }
                }
            }
        };

        struct System : Kernel<double> {
            Result result;
            Field rhs;

            array<vector<int>, 8> colors;
            const array<Basis, 27> rule = basis(true);

            void setup(const Model& model)
            {
                for (const auto& m : model.materials)
                    m.validate();
                Index n, fine;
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
                if (model.temperature.size() != static_cast<size_t>(n[0]) * n[1] * n[2]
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
                            const auto& law = model.materials.at(region);
                            array<double, 8> t;
                            for (int a = 0; a < 8; ++a) {
                                t[a] = model.temperature[id({i + a % 2, j + a / 2 % 2, k + a / 4}, n)];
                                if (!(t[a] >= law.table.front().temperature && t[a] <= law.table.back().temperature))
                                    throw out_of_range("Vertex outside material temperature range");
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
                                        const auto& axis = model.axes[d];
                                        p[d] = lerp(axis[base[d]], axis[base[d] + 1], local[d]);
                                    }
                                    result.points.push_back(p);
                                    result.temperature.push_back(interpolate(t, local));
                                }
                                e.nodes[a] = node;
                            }
                            colors[i % 2 + 2 * (j % 2) + 4 * (k % 2)].push_back(int(result.elements.size()));
                            result.elements.push_back(e);
                        }
                if (result.elements.empty())
                    throw invalid_argument("Empty mesh");
                for (int q = 0; q < 27; ++q)
                    gradients[q] = rule[q].gradient;
                data.resize(result.elements.size());
                rhs.resize(result.points.size());
                diagonal.resize(rhs.size());
                for (size_t k = 0; k < data.size(); ++k)
                    assemble(k, model);
                for (size_t i = 0; i < rhs.size(); ++i) {
                    Vec u = model.prescribed(result.points[i]);
                    for (int j = 0; j < 3; ++j) {
                        if (isnan(u[j])) {
                            u[j] = 0;
                            ++result.free_dofs;
                        }
                        else {
                            if (!isfinite(u[j]))
                                throw invalid_argument("Invalid prescribed displacement");
                            diagonal[i][j] = 0;
                        }
                    }
                    result.displacement.push_back(u);
                }
            }

            void assemble(size_t k, const Model& model)
            {
                const auto& e = result.elements[k];
                const auto& law = model.materials[e.region];
                auto h = size_of(result, e);
                Vec inv = data[k].inv = {1 / h[0], 1 / h[1], 1 / h[2]};
                array<double, 8> t;
                for (int a = 0; a < 8; ++a)
                    t[a] = result.temperature[e.nodes[2 * (a % 2) + 6 * (a / 2 % 2) + 18 * (a / 4)]];
                Local load {};
                for (int q = 0; q < 27; ++q) {
                    Vec p;
                    for (int d = 0; d < 3; ++d)
                        p[d] = 0.5 + sqrt(0.15) * (digit(q)[d] - 1);
                    double temp = interpolate(t, p);
                    auto& c = data[k].weighted[q];
                    c = law.stiffness(temp);
                    for (auto& row : c)
                        for (double& v : row)
                            v *= rule[q].weight * h[0] * h[1] * h[2];
                    const auto& g = rule[q].gradient;
                    scatter_stress(load, g, multiply(c, law.thermal_strain(temp)), inv);
                    constexpr int index[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
                    for (int a = 0; a < 27; ++a) {
                        Vec d {g[a][0] * inv[0], g[a][1] * inv[1], g[a][2] * inv[2]};
                        for (int r = 0; r < 3; ++r)
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j)
                                    diagonal[e.nodes[a]][r] += d[i] * c[index[r][i]][index[r][j]] * d[j];
                    }
                }
                for (int a = 0; a < 27; ++a)
                    for (int j = 0; j < 3; ++j)
                        rhs[e.nodes[a]][j] += load[a][j];
            }

            void apply(const Field& u, Field& out) const { Kernel<double>::apply(result, colors, u, out); }
        };
        // P is trilinear interpolation restricted to free displacement components.
        // Assemble P^T K P elementwise so even prescribed Q2 midpoints are respected.
        struct Auxiliary : Kernel<float> {
            const System& sys;
            detail::Boomer amg;
            struct Entry {
                int corner;
                float weight;
            };
            struct Link {
                int fine, coarse;
                float weight;
            };
            vector<Link> transfer;
            Field work, r, z;
            vector<float> load, correction;

            static int vertex(int a) { return 2 * (a % 2) + 6 * (a / 2 % 2) + 18 * (a / 4); }

            explicit Auxiliary(const System& s) : sys(s), work(s.rhs.size()), r(work.size()), z(work.size())
            {
                // Round the assembled coefficients once, keeping geometry and material sampling identical.
                diagonal.resize(work.size());
                for (size_t i = 0; i < work.size(); ++i)
                    std::copy_n(s.diagonal[i].begin(), 3, diagonal[i].begin());
                for (int q = 0; q < 27; ++q)
                    for (int i = 0; i < 27; ++i)
                        std::copy_n(s.gradients[q][i].begin(), 3, gradients[q][i].begin());
                data.resize(s.data.size());
                for (size_t k = 0; k < data.size(); ++k) {
                    std::copy_n(s.data[k].inv.begin(), 3, data[k].inv.begin());
                    for (int q = 0; q < 27; ++q)
                        for (int j = 0; j < 6; ++j)
                            std::copy_n(s.data[k].weighted[q][j].begin(), 6, data[k].weighted[q][j].begin());
                }
                vector<int> ids(s.rhs.size(), -1);
                int count = 0;
                for (const auto& e : s.result.elements)
                    for (int a = 0; a < 8; ++a) {
                        int i = e.nodes[vertex(a)];
                        if (ids[i] < 0 && diagonal[i] != Vec {})
                            ids[i] = count++;
                    }
                if (!count)
                    return;
                load.resize(3 * count);
                correction.resize(load.size());
                amg.begin(3 * count);

                transfer.reserve(10 * s.rhs.size());
                vector<bool> seen(s.rhs.size());
                array<vector<Entry>, 27> weights;
                for (int i = 0; i < 27; ++i)
                    for (int a = 0; a < 8; ++a) {
                        float w = 1;
                        for (int j = 0; j < 3; ++j) {
                            float x = 0.5 * digit(i)[j];
                            w *= ((a >> j) & 1) ? x : 1 - x;
                        }
                        if (w)
                            weights[i].push_back({a, w});
                    }
                for (size_t k = 0; k < s.data.size(); ++k) {
                    const auto& nodes = s.result.elements[k].nodes;
                    for (int i = 0; i < 27; ++i) {
                        if (seen[nodes[i]])
                            continue;
                        seen[nodes[i]] = true;
                        for (auto [a, w] : weights[i]) {
                            int v = nodes[vertex(a)];
                            if (ids[v] >= 0)
                                for (int j = 0; j < 3; ++j)
                                    if (diagonal[v][j] && diagonal[nodes[i]][j])
                                        transfer.push_back({3 * nodes[i] + j, 3 * ids[v] + j, w});
                        }
                    }
                    assemble(k, ids, weights);
                }
                amg.setup();
            }

            void assemble(size_t k, const vector<int>& ids, const array<vector<Entry>, 27>& weights)
            {
                const auto& cell = data[k];
                const auto& nodes = sys.result.elements[k].nodes;
                int local[8], indices[24], n = 0;
                for (int a = 0; a < 8; ++a) {
                    int v = ids[nodes[vertex(a)]];
                    local[a] = v < 0 ? -1 : n;
                    if (v >= 0)
                        for (int j = 0; j < 3; ++j)
                            indices[n++] = 3 * v + j;
                }
                if (!n)
                    return;
                float K[24 * 24] {};
                constexpr int component[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
                for (int q = 0; q < 27; ++q) {
                    float B[24][6] {};
                    for (int i = 0; i < 27; ++i) {
                        const auto& g = gradients[q][i];
                        for (auto [a, w] : weights[i]) {
                            if (local[a] < 0)
                                continue;
                            for (int j = 0; j < 3; ++j) {
                                if (!diagonal[nodes[i]][j] || !diagonal[nodes[vertex(a)]][j])
                                    continue;
                                for (int d = 0; d < 3; ++d)
                                    B[local[a] + j][component[j][d]] += w * g[d] * cell.inv[d];
                            }
                        }
                    }
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < 6; ++j) {
                            float v = 0;
                            for (int d = 0; d < 6; ++d)
                                v += B[i][d] * cell.weighted[q][d][j];
                            for (int l = 0; l < n; ++l)
                                K[n * i + l] += v * B[l][j];
                        }
                }
                // Preserve xyz ordering for hypre at partially constrained corners.
                for (int a = 0; a < 8; ++a)
                    if (local[a] >= 0)
                        for (int j = 0; j < 3; ++j)
                            if (!diagonal[nodes[vertex(a)]][j]) {
                                int i = local[a] + j;
                                K[n * i + i] = 1;
                            }
                amg.add(n, indices, K);
            }

            void apply(const Kernel<double>::Field& input, Kernel<double>::Field& output)
            {
                for (size_t i = 0; i < r.size(); ++i)
                    std::copy_n(input[i].begin(), 3, r[i].begin());
                auto smooth = [&](float omega) {
                    Kernel<float>::apply(sys.result, sys.colors, z, work);
                    for (size_t i = 0; i < z.size(); ++i)
                        for (int j = 0; j < 3; ++j)
                            if (float d = diagonal[i][j])
                                z[i][j] += omega * (r[i][j] - work[i][j]) / d;
                };
                for (size_t i = 0; i < z.size(); ++i)
                    for (int j = 0; j < 3; ++j) {
                        float d = diagonal[i][j];
                        z[i][j] = d ? 0.26f * r[i][j] / d : 0;
                    }
                smooth(1.05f);
                if (!load.empty()) {
                    Kernel<float>::apply(sys.result, sys.colors, z, work);
                    fill(load.begin(), load.end(), 0);
                    for (auto [i, a, w] : transfer)
                        load[a] += w * (r[i / 3][i % 3] - work[i / 3][i % 3]);
                    amg.apply(load.data(), correction.data());
                    for (auto [i, a, w] : transfer)
                        z[i / 3][i % 3] += w * correction[a];
                }
                smooth(1.05f);
                smooth(0.26f);
                for (size_t i = 0; i < z.size(); ++i)
                    std::copy_n(z[i].begin(), 3, output[i].begin());
            }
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

    Result solve(const Model& model, double tolerance, int limit)
    {
        if (!(tolerance > 0 && tolerance < 1) || limit < 1)
            throw invalid_argument("Invalid PCG controls");
        auto start = Clock::now();
        System sys;
        sys.setup(model);
        auto& result = sys.result;
        auto& u = result.displacement;
        Auxiliary aux(sys);
        auto ready = Clock::now();
        result.setup_seconds = chrono::duration<double>(ready - start).count();
        Field r(u.size()), p(u.size()), ap(u.size()), z(u.size());
        auto residual = [&] {
            sys.apply(u, ap);
            for (size_t i = 0; i < u.size(); ++i)
                for (int j = 0; j < 3; ++j)
                    r[i][j] = sys.diagonal[i][j] ? sys.rhs[i][j] - ap[i][j] : 0;
            return sqrt(dot(r, r));
        };
        double initial = residual(), norm = initial, previous = 0;
        if (!isfinite(initial))
            throw runtime_error("Invalid initial residual");
        while (norm > tolerance * initial) {
            if (++result.iterations > limit)
                throw runtime_error("PCG iteration limit exceeded");
            aux.apply(r, z);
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
                    if (sys.diagonal[i][j])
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
            auto v = Kernel<double>::strain(u, nodal[a].gradient, {1 / h[0], 1 / h[1], 1 / h[2]});
            auto th = mat.thermal_strain(t);
            for (int j = 0; j < 6; ++j)
                v[j] -= th[j];
            s[a] = Kernel<double>::multiply(mat.stiffness(t), v);
        }
        return s;
    }
} // namespace thermo
