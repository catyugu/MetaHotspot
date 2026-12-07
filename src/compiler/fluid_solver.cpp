#include "fluid_solver.hpp"
#include "fluid_physics.hpp"

#include "linear/solver.hpp"
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace mhs::compiler::fluid {
    namespace {
        using Sparse = Eigen::SparseMatrix<double>;
        using Triplet = Eigen::Triplet<double>;
        using Vector = Eigen::VectorXd;
        using Form = std::vector<std::pair<int, double>>;
        struct Face {
            int cell, side, neighbor, port;
            double area;
        };
        struct Side {
            std::vector<int> faces;
            double open_area = 0;
        };
        struct Port {
            int row = -1;
            int first_cell = -1;
            double area = 0;
        };
        double volume(const HydraulicCell& c)
        {
            return c.width[0] * c.width[1] * c.width[2];
        }
        double area(const HydraulicCell& c, int a)
        {
            return c.width[(a + 1) % 3] * c.width[(a + 2) % 3];
        }
        int sign(int side) { return side % 2 ? 1 : -1; }
        bool positive(double x) { return std::isfinite(x) && x > 0; }
        int index(std::size_t n)
        {
            if (n >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::length_error("hydraulic system exceeds sparse index capacity");
            return static_cast<int>(n);
        }
        int root(std::vector<int>& parent, int i)
        {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        }
        void unite(std::vector<int>& parent, int a, int b)
        {
            const int x = root(parent, a), y = root(parent, b);
            if (x != y)
                parent[std::max(x, y)] = std::min(x, y);
        }
        void append(Form& to, const Form& from, double scale)
        {
            for (const auto& [i, c] : from)
                to.emplace_back(i, scale * c);
        }
        void outer(std::vector<Triplet>& entries, const Form& form, double scale)
        {
            for (const auto& [i, a] : form)
                for (const auto& [j, b] : form)
                    entries.emplace_back(i, j, scale * a * b);
        }
        void integrate(std::vector<Triplet>& entries, const Form& left, const Form& right, double scale)
        {
            // Exact integral of the square of a linear axial profile.
            constexpr double t = 0.2886751345948129;
            for (double x : {0.5 - t, 0.5 + t}) {
                Form form;
                append(form, left, 1 - x);
                append(form, right, x);
                outer(entries, form, scale / 2);
            }
        }
        linear::SolverPtr make_amg(const Sparse& a, double tolerance)
        {
            Eigen::SparseMatrix<double, Eigen::RowMajor> csr = a;
            csr.makeCompressed();
            const auto n = static_cast<std::size_t>(csr.rows());
            const auto nnz = static_cast<std::size_t>(csr.nonZeros());
            auto solver = linear::create_solver({linear::SolverType::Amg, {tolerance, 1000}});
            solver->compute({n, n, {csr.outerIndexPtr(), n + 1}, {csr.innerIndexPtr(), nnz}, {csr.valuePtr(), nnz}});
            return solver;
        }
        Vector solve_amg(linear::Solver& solver, const Vector& rhs)
        {
            Vector x = Vector::Zero(rhs.size());
            const auto n = static_cast<std::size_t>(rhs.size());
            const auto result = solver.solve({rhs.data(), n}, {x.data(), n});
            if (!result.success || !x.allFinite())
                throw std::runtime_error("hydraulic AMG failed: " + std::to_string(result.iterations)
                    + " iterations, residual " + std::to_string(result.relative_residual));
            return x;
        }

        Vector solve_hydraulic_system(
            Sparse R, Sparse B, Vector f, Vector b, const Vector& drag, Vector pressure_mass)
        {
            // Equilibrate both blocks. Coordinates of the momentum block are
            // face volume flux divided by area, and auxiliary tangential traces.
            const Vector d = R.diagonal().array().sqrt().inverse();
            if (!d.allFinite() || (d.array() <= 0).any())
                throw std::runtime_error("invalid hydraulic momentum diagonal");
            // The Darcy resistance is a pressure preconditioner only; it never
            // changes the momentum operator or the converged face fluxes.
            const Vector inv_drag = drag.array().sqrt().inverse();
            const Sparse Bd = B * inv_drag.asDiagonal();
            Sparse SD = Bd * Bd.transpose();
            R = d.asDiagonal() * R * d.asDiagonal();
            B = B * d.asDiagonal();
            f.array() *= d.array();
            Sparse S0 = B * B.transpose();
            const Vector s = S0.diagonal().array().sqrt().inverse();
            if (!s.allFinite() || (s.array() <= 0).any())
                throw std::runtime_error("invalid hydraulic pressure diagonal");
            B = s.asDiagonal() * B;
            SD = s.asDiagonal() * SD * s.asDiagonal();
            pressure_mass.array() /= s.array().square();
            b.array() *= s.array();
            const double scale = std::max(f.norm(), b.norm());
            if (scale == 0)
                return Vector::Zero(R.rows());
            if (!std::isfinite(scale))
                throw std::runtime_error("invalid hydraulic load scale");
            f /= scale;
            b /= scale;
            if (B.rows() == 0) {
                auto solver = make_amg(R, 1e-12);
                const Vector x = solve_amg(*solver, f);
                if (!((R * x - f).norm() <= 1e-10 * f.norm()))
                    throw std::runtime_error("hydraulic momentum solve did not converge");
                return (scale * d.array() * x.array()).matrix();
            }
            // Augment only the preconditioner, after both blocks have been
            // equilibrated. The outer residual always uses the original system.
            constexpr double gamma = 1;
            constexpr double inner_tolerance = 0.1;
            const Sparse Bt = B.transpose();
            const Sparse augmented = R + gamma * (Bt * B);
            auto momentum = make_amg(augmented, inner_tolerance);
            auto pressure = make_amg(SD, inner_tolerance);
            const Eigen::Index nv = R.rows(), np = B.rows(), n = nv + np;
            Vector rhs(n);
            rhs << f, b;
            auto apply = [&](const Vector& x) -> Vector {
                Vector y(n);
                y.head(nv) = R * x.head(nv) + Bt * x.tail(np);
                y.tail(np) = B * x.head(nv);
                return y;
            };
            auto precondition = [&](const Vector& r) -> Vector {
                Vector z(n);
                z.head(nv) = solve_amg(*momentum, r.head(nv) + gamma * (Bt * r.tail(np)));
                const Vector pr = B * z.head(nv) - r.tail(np);
                z.tail(np) = solve_amg(*pressure, pr) + ((pressure_mass.array() + gamma) * pr.array()).matrix();
                // Lower triangular block preconditioning.
                return z;
            };
            // Inexact inner AMG solves are variable preconditioners. Flexible
            // GMRES retains their actual images instead of assuming linearity.
            constexpr int max_iterations = 1000;
            const int restart = static_cast<int>(std::min<Eigen::Index>(32, n));
            const double target = 1e-10 * rhs.norm();
            Vector x = Vector::Zero(n), r = rhs;
            Eigen::MatrixXd basis(n, restart + 1), preconditioned(n, restart);
            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(restart + 1, restart);
            Vector c(restart), sn(restart), g(restart + 1);
            int iterations = 0;
            while (r.norm() > target && iterations < max_iterations) {
                const double beta = r.norm();
                basis.col(0) = r / beta;
                g.setZero();
                g[0] = beta;
                int k = 0;
                for (; k < restart && iterations < max_iterations; ++k, ++iterations) {
                    preconditioned.col(k) = precondition(basis.col(k));
                    Vector w = apply(preconditioned.col(k));
                    H.col(k).setZero();
                    // Reorthogonalized modified Gram-Schmidt.
                    for (int pass = 0; pass < 2; ++pass)
                        for (int j = 0; j <= k; ++j) {
                            const double a = basis.col(j).dot(w);
                            H(j, k) += a;
                            w -= a * basis.col(j);
                        }
                    H(k + 1, k) = w.norm();
                    if (H(k + 1, k) > 0)
                        basis.col(k + 1) = w / H(k + 1, k);
                    for (int j = 0; j < k; ++j) {
                        const double a = H(j, k), next = H(j + 1, k);
                        H(j, k) = c[j] * a + sn[j] * next;
                        H(j + 1, k) = -sn[j] * a + c[j] * next;
                    }
                    const double h = std::hypot(H(k, k), H(k + 1, k));
                    if (!positive(h))
                        throw std::runtime_error("hydraulic FGMRES breakdown");
                    c[k] = H(k, k) / h;
                    sn[k] = H(k + 1, k) / h;
                    H(k, k) = h;
                    H(k + 1, k) = 0;
                    g[k + 1] = -sn[k] * g[k];
                    g[k] *= c[k];
                    if (std::abs(g[k + 1]) <= target) {
                        ++k;
                        ++iterations;
                        break;
                    }
                }
                const Vector y = H.topLeftCorner(k, k).triangularView<Eigen::Upper>().solve(g.head(k));
                x += preconditioned.leftCols(k) * y;
                r = rhs - apply(x);
            }
            if (!x.allFinite() || !(r.norm() <= target))
                throw std::runtime_error("hydraulic FGMRES did not converge");
            return (scale * d.array() * x.head(nv).array()).matrix();
        }
    }

    HydraulicResult solve_hydraulics(std::span<const HydraulicCell> cells,
        std::span<const HydraulicPort> ports, std::span<const HydraulicPatch> patches)
    {
        const int n = index(cells.size());
        index(cells.size() + ports.size());
        HydraulicResult result;
        result.positive_mass_flux.resize(n);
        result.wall_resistance_length.resize(n);
        result.cell_mass.resize(n);
        result.boundary_mass_flux.resize(patches.size());
        if (!n)
            return result;
        std::vector<Port> port_data(ports.size());
        std::vector<Side> sides(6 * cells.size());
        std::vector<Face> faces;
        std::vector<int> patch_faces(patches.size());
        std::vector<int> parent(cells.size() + ports.size());
        std::iota(parent.begin(), parent.end(), 0);
        auto side = [&](int c, int s) -> Side& { return sides[6 * static_cast<std::size_t>(c) + s]; };
        for (int c = 0; c < n; ++c) {
            const auto& cell = cells[c];
            if (!positive(cell.viscosity) || !positive(cell.density))
                throw std::invalid_argument("hydraulic viscosity and reference density must be positive and finite");
            for (int a = 0; a < 3; ++a) {
                const int j = cell.neighbors[2 * a + 1];
                if (j < 0)
                    continue;
                const int id = index(faces.size());
                const double A = area(cell, a);
                faces.push_back({c, 2 * a + 1, j, -1, A});
                side(c, 2 * a + 1) = {{id}, A};
                side(j, 2 * a) = {{id}, A};
                unite(parent, c, j);
            }
        }
        std::map<std::tuple<int, int, int>, int> groups;
        for (std::size_t k = 0; k < patches.size(); ++k) {
            const auto& p = patches[k];
            auto [it, inserted] = groups.try_emplace({p.cell, p.side, p.port}, index(faces.size()));
            if (inserted) {
                faces.push_back({p.cell, p.side, -1, p.port, 0});
                side(p.cell, p.side).faces.push_back(it->second);
            }
            faces[it->second].area += p.area;
            patch_faces[k] = it->second;
            side(p.cell, p.side).open_area += p.area;
            auto& port = port_data[p.port];
            port.area += p.area;
            port.first_cell = p.cell;
            if (ports[p.port].kind == PortKind::MassFlow || ports[p.port].pump_resistance > 0)
                unite(parent, p.cell, n + p.port);
        }
        // Scan each fluid chord once. Distances are to the two geometric ends,
        // not to a fictitious wall of the velocity dual cell.
        std::vector<std::array<double, 6>> distances(n);
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < n; ++c) {
                if (cells[c].neighbors[2 * a] >= 0)
                    continue;
                double H = 0;
                for (int j = c; j >= 0; j = cells[j].neighbors[2 * a + 1])
                    H += cells[j].width[a];
                double offset = 0;
                for (int j = c; j >= 0; j = cells[j].neighbors[2 * a + 1]) {
                    const double h = cells[j].width[a];
                    distances[j][2 * a] = offset + h / 2;
                    distances[j][2 * a + 1] = std::max(h / 2, H - offset - h / 2);
                    result.wall_resistance_length[j][a] = wall_resistance_length(h, H);
                    offset += h;
                }
            }
        std::vector<double> density(parent.size(), 0);
        for (int c = 0; c < n; ++c) {
            const int r = root(parent, c);
            if (density[r] == 0)
                density[r] = cells[c].density;
            if (std::abs(cells[c].density - density[r]) > 1e-8 * density[r])
                throw std::invalid_argument("connected incompressible fluid requires one reference density");
            result.cell_mass[c] = density[r] * volume(cells[c]);
        }
        int pressure_count = n;
        std::vector<bool> anchored(parent.size(), false);
        std::vector<double> pressure_origin(parent.size(), 0);
        for (std::size_t k = 0; k < ports.size(); ++k) {
            const auto& p = ports[k];
            auto& data = port_data[k];
            if (!std::isfinite(p.value) || !std::isfinite(p.pump_resistance) || p.pump_resistance < 0)
                throw std::invalid_argument("invalid hydraulic port value or pump resistance");
            if (data.first_cell < 0) {
                if (p.kind == PortKind::MassFlow && p.value != 0)
                    throw std::invalid_argument("nonzero mass-flow port has no fluid faces");
                continue;
            }
            if (p.kind == PortKind::MassFlow || p.pump_resistance > 0)
                data.row = pressure_count++;
        }
        for (const auto& f : faces)
            if (f.port >= 0 && ports[f.port].kind == PortKind::Pressure) {
                const int r = root(parent, f.cell);
                if (!anchored[r])
                    pressure_origin[r] = ports[f.port].value;
                anchored[r] = true;
            }
        std::vector<double> rhs(pressure_count, 0), total(parent.size(), 0), magnitude(parent.size(), 0);
        for (std::size_t k = 0; k < ports.size(); ++k) {
            const auto& p = ports[k];
            const auto& data = port_data[k];
            if (data.row < 0 || p.kind != PortKind::MassFlow)
                continue;
            const int r = root(parent, data.first_cell);
            const double q = p.value / density[r];
            rhs[data.row] = q;
            total[r] += q;
            magnitude[r] += std::abs(q);
        }
        std::vector<int> rows(pressure_count, -1);
        int nr = 0;
        for (int c = 0; c < n; ++c) {
            const int r = root(parent, c);
            if (c == r && !anchored[r]) {
                if (std::abs(total[r]) > 1e-10 * magnitude[r])
                    throw std::invalid_argument("unbalanced mass-flow component without pressure reference");
            }
            else
                rows[c] = nr++;
        }
        for (int k = n; k < pressure_count; ++k)
            rows[k] = nr++;
        if (faces.empty())
            return result;
        std::vector<Triplet> energy, incidence;
        std::vector<double> force(faces.size(), 0);
        int unknowns = index(faces.size());
        auto add_incidence = [&](int row, int col, double value) {
            if (rows[row] >= 0)
                incidence.emplace_back(rows[row], col, value);
        };
        for (int i = 0; i < index(faces.size()); ++i) {
            const auto& f = faces[i];
            const double A = sign(f.side) * f.area;
            add_incidence(f.cell, i, A);
            if (f.neighbor >= 0)
                add_incidence(f.neighbor, i, -A);
            else if (port_data[f.port].row >= 0)
                add_incidence(port_data[f.port].row, i, -A);
            else
                force[i] = -A * (ports[f.port].value - pressure_origin[root(parent, f.cell)]);
        }
        for (std::size_t k = 0; k < ports.size(); ++k) {
            const auto& p = ports[k];
            const auto& data = port_data[k];
            if (data.row < 0 || p.kind != PortKind::Pressure)
                continue;
            const int i = unknowns++;
            add_incidence(data.row, i, -data.area);
            energy.emplace_back(i, i, p.pump_resistance * data.area * data.area);
            force.push_back(data.area * (p.value - pressure_origin[root(parent, data.first_cell)]));
        }
        // Share tangential traces at physical edges. A missing normal face is
        // zero (no penetration); a fully open port has free tangential traction.
        std::map<std::array<std::size_t, 3>, int> traces;
        const auto side_id = [](int c, int s) { return 6 * static_cast<std::size_t>(c) + s; };
        auto full_port = [&](int c, int s) {
            return cells[c].neighbors[s] < 0 && side(c, s).open_area >= area(cells[c], s / 2) * (1 - 1e-10);
        };
        auto mean = [&](int c, int s) {
            Form form;
            for (int i : side(c, s).faces)
                form.emplace_back(i, faces[i].area / area(cells[c], s / 2));
            return form;
        };
        auto trace = [&](int c, int s, int t) -> Form {
            if (side(c, s).faces.empty())
                return {};
            const int j = cells[c].neighbors[t];
            // The normal face is shared with the opposite cell, if present.
            auto canonical_side = [&](int v, int w) {
                const int other = cells[v].neighbors[w];
                return other >= 0 ? std::min(side_id(v, w), side_id(other, w ^ 1)) : side_id(v, w);
            };
            const auto a = canonical_side(c, s);
            std::array<std::size_t, 3> key;
            if (j >= 0) {
                if (side(j, s).faces.empty())
                    return {};
                const auto b = canonical_side(j, s);
                key = {std::min(a, b), std::max(a, b), static_cast<std::size_t>(t / 2)};
            }
            else {
                if (!full_port(c, t))
                    return {};
                key = {a, std::numeric_limits<std::size_t>::max(), static_cast<std::size_t>(t)};
            }
            auto [it, inserted] = traces.try_emplace(key, unknowns);
            if (inserted)
                ++unknowns;
            return {{it->second, 1}};
        };
        for (int c = 0; c < n; ++c) {
            const auto& cell = cells[c];
            const double V = cell.viscosity * volume(cell);
            for (int s = 0; s < 6; ++s) {
                const auto& face = side(c, s);
                if (cell.neighbors[s] >= 0 || face.faces.empty())
                    continue;
                const double A = area(cell, s / 2);
                if (face.open_area > A * (1 + 1e-10))
                    throw std::invalid_argument("hydraulic patches exceed physical face area");
                if (face.faces.size() == 1 && full_port(c, s))
                    continue;
                // Sub-port variation decays linearly to the side mean at the
                // cell center. Include the closed portion with zero velocity.
                const double scale = 2 * V / (cell.width[s / 2] * cell.width[s / 2]);
                const Form m = mean(c, s);
                for (int i : face.faces) {
                    Form variation {{i, 1}};
                    append(variation, m, -1);
                    outer(energy, variation, scale * faces[i].area / A);
                }
                outer(energy, m, scale * std::max(0.0, 1 - face.open_area / A));
            }
            for (int a = 0; a < 3; ++a) {
                const Form normal[] = {mean(c, 2 * a), mean(c, 2 * a + 1)};
                if (normal[0].empty() && normal[1].empty())
                    continue;
                Form derivative = normal[1];
                append(derivative, normal[0], -1);
                outer(energy, derivative, V / (cell.width[a] * cell.width[a]));
                int d = a == 0 ? 1 : 0, e = a == 2 ? 1 : 2;
                auto H = [&](int axis) { return distances[c][2 * axis] + distances[c][2 * axis + 1]; };
                auto closed = [&](int axis) {
                    return side(c, 2 * axis).faces.empty() && side(c, 2 * axis + 1).faces.empty();
                };
                if (closed(d) && closed(e)) {
                    integrate(energy, normal[0], normal[1], V / rectangular_permeability(cell.width[d], cell.width[e]));
                    continue;
                }
                if (H(d) > H(e))
                    std::swap(d, e);
                std::array<double, 3> alpha {};
                alpha[d] = parabolic_moment(distances[c][2 * d], distances[c][2 * d + 1], cell.width[d]);
                alpha[e] = screened_moment(distances[c][2 * e], distances[c][2 * e + 1], cell.width[e], H(d) / std::sqrt(10.0));
                for (int t : {d, e}) {
                    Form difference[2], mean_error[2];
                    for (int s = 0; s < 2; ++s) {
                        const Form left = trace(c, 2 * a + s, 2 * t);
                        const Form right = trace(c, 2 * a + s, 2 * t + 1);
                        difference[s] = right;
                        append(difference[s], left, -1);
                        mean_error[s] = normal[s];
                        append(mean_error[s], left, -0.5);
                        append(mean_error[s], right, -0.5);
                    }
                    const double factor = V / (cell.width[t] * cell.width[t]) * alpha[t == d ? e : d];
                    integrate(energy, difference[0], difference[1], factor);
                    integrate(energy, mean_error[0], mean_error[1], 12 * factor);
                }
            }
        }
        force.resize(unknowns, 0);
        Sparse R(unknowns, unknowns), B(nr, unknowns);
        R.setFromTriplets(energy.begin(), energy.end());
        B.setFromTriplets(incidence.begin(), incidence.end());
        std::vector<Triplet>().swap(energy);
        std::vector<Triplet>().swap(incidence);
        Vector drag = R.diagonal();
        for (int i = 0; i < index(faces.size()); ++i) {
            const auto& f = faces[i];
            const int a = f.side / 2, d = (a + 1) % 3, e = (a + 2) % 3;
            auto half_drag = [&](int c) {
                const double H = distances[c][2 * d] + distances[c][2 * d + 1];
                const double W = distances[c][2 * e] + distances[c][2 * e + 1];
                return cells[c].viscosity * volume(cells[c]) * f.area / area(cells[c], a)
                    / (2 * rectangular_permeability(H, W));
            };
            drag[i] = half_drag(f.cell) + (f.neighbor >= 0 ? half_drag(f.neighbor) : 0);
        }
        Vector pressure_mass = Vector::Zero(nr);
        for (int c = 0; c < n; ++c)
            if (rows[c] >= 0)
                pressure_mass[rows[c]] = cells[c].viscosity / volume(cells[c]);
        Vector b(nr);
        for (int i = 0; i < pressure_count; ++i)
            if (rows[i] >= 0)
                b[rows[i]] = rhs[i];
        const Vector x = solve_hydraulic_system(std::move(R), std::move(B),
            Eigen::Map<const Vector>(force.data(), unknowns), std::move(b), drag, std::move(pressure_mass));
        std::vector<double> mass(faces.size());
        for (int i = 0; i < index(faces.size()); ++i) {
            const auto& f = faces[i];
            mass[i] = x[i] * f.area * density[root(parent, f.cell)];
            if (f.neighbor >= 0)
                result.positive_mass_flux[f.cell][f.side / 2] = mass[i];
        }
        for (std::size_t k = 0; k < patches.size(); ++k) {
            const int i = patch_faces[k];
            result.boundary_mass_flux[k] = sign(faces[i].side) * mass[i] * patches[k].area / faces[i].area;
        }
        return result;
    }
}
