#include "thermal.hpp"
#include "extraction.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <utility>

namespace experiment {
    constexpr int sketch_rows = 512, spectral_order = 10;

    // CountSketch plus low modes of the separable Robin lower-envelope operator.
    // This approximates the dual energy metric for *selection*, not certification.
    struct Sketch {
        std::vector<int> row, sign;
        std::array<Matrix, 3> Q;
        std::vector<int> modes;
        Vector lambda;
        double tail = 0., mass = 0.;
        Sketch(const Thermal& m, unsigned seed, bool energy) : row(n), sign(n), mass(m.mass.minCoeff())
        {
            std::mt19937 rng(seed);
            for (int i = 0; i < n; ++i) { row[i] = rng() % sketch_rows; sign[i] = rng() % 2 ? 1 : -1; }
            if (!energy) return;
            std::array<Vector, 3> eigen;
            for (int a = 0; a < 3; ++a) {
                const int size = dims[a];
                const double k = 10. * dx;
                Matrix A = Matrix::Zero(size, size);
                A.diagonal().setConstant(2 * k);
                A(0, 0) = A(size - 1, size - 1) = k + conductance(htc_min);
                A.diagonal(1).setConstant(-k); A.diagonal(-1).setConstant(-k);
                Eigen::SelfAdjointEigenSolver<Matrix> es(A);
                eigen[a] = es.eigenvalues(); Q[a] = es.eigenvectors().leftCols(spectral_order);
            }
            tail = std::min({eigen[0][spectral_order] + eigen[1][0] + eigen[2][0],
                eigen[0][0] + eigen[1][spectral_order] + eigen[2][0], eigen[0][0] + eigen[1][0] + eigen[2][spectral_order]});
            std::vector<double> l;
            for (int i = 0; i < spectral_order; ++i) for (int j = 0; j < spectral_order; ++j) for (int k = 0; k < spectral_order; ++k) {
                const double value = eigen[0][i] + eigen[1][j] + eigen[2][k];
                if (value < tail) { modes.push_back((i * spectral_order + j) * spectral_order + k); l.push_back(value); }
            }
            lambda = Eigen::Map<const Vector>(l.data(), l.size());
        }
        Eigen::Index size() const { return sketch_rows + static_cast<Eigen::Index>(modes.size()); }
        Matrix project(const Matrix& x) const
        {
            Matrix y = Matrix::Zero(size(), x.cols());
            for (Eigen::Index c = 0; c < x.cols(); ++c) {
                for (int i = 0; i < n; ++i) y(row[i], c) += sign[i] * x(i, c);
                if (modes.empty()) continue;
                const int d = spectral_order;
                const Eigen::Map<const Matrix> cells(x.col(c).data(), dims[2], dims[0] * dims[1]);
                const Matrix z = Q[2].transpose() * cells;
                Matrix yz(d * d, dims[0]);
                for (int i = 0; i < dims[0]; ++i) {
                    const Matrix block = z.middleCols(i * dims[1], dims[1]) * Q[1];
                    yz.col(i) = Eigen::Map<const Vector>(block.data(), d * d);
                }
                const Matrix xyz = yz * Q[0];
                for (std::size_t i = 0; i < modes.size(); ++i) y(sketch_rows + i, c) = xyz.data()[modes[i]];
            }
            return y;
        }
        void weight(Matrix& r, double shift) const
        {
            const double tau = tail + shift * mass;
            r.topRows(sketch_rows) /= std::sqrt(tau);
            for (Eigen::Index i = 0; i < lambda.size(); ++i)
                r.row(sketch_rows + i) *= std::sqrt(std::max(0., 1. / (lambda[i] + shift * mass) - 1. / tau));
        }
    };

    enum class Method { BlockGreedy, SinglePca, CrossPca };
    const char* name(Method method)
    {
        switch (method) {
        case Method::BlockGreedy: return "block_greedy";
        case Method::SinglePca: return "single_pca";
        case Method::CrossPca: return "cross_pca";
        }
        throw std::logic_error("Unknown method");
    }
    struct Candidate { Matrix z, residual, normalize; double score; };
    struct Basis {
        const Thermal& m;
        bool energy;
        Sketch sketch;
        Matrix V, B, SB;
        std::array<Matrix, terms> A, SA;
        int rank = 0;
        Basis(const Thermal& model, int capacity, unsigned seed, bool weighted)
            : m(model), energy(weighted), sketch(m, seed, energy), V(n, capacity), B(capacity, ports), SB(sketch.project(m.B))
        {
            for (int t = 0; t < terms; ++t) {
                A[t].resize(capacity, capacity); SA[t].resize(sketch.size(), capacity);
            }
        }
        void append(const Matrix& x)
        {
            const int old = rank;
            for (Eigen::Index j = 0; j < x.cols(); ++j) {
                Vector v = x.col(j);
                const double norm = v.norm();
                for (int pass = 0; pass < 2; ++pass) {
                    const Vector coeff = V.leftCols(rank).transpose() * v;
                    v.noalias() -= V.leftCols(rank) * coeff;
                }
                const double remaining = v.norm();
                if (remaining > 1e-9 * norm) V.col(rank++) = v / remaining;
            }
            if (rank == old) throw std::runtime_error("No basis growth");
            const int added = rank - old;
            const Matrix new_columns = V.middleCols(old, added);
            B.middleRows(old, added).noalias() = new_columns.transpose() * m.B;
            for (int t = 0; t < terms; ++t) {
                const Matrix AX = m.apply(t, new_columns);
                const Matrix gram = V.leftCols(rank).transpose() * AX;
                A[t].block(0, old, rank, added) = gram;
                A[t].block(old, 0, added, old) = gram.topRows(old).transpose();
                SA[t].middleCols(old, added) = sketch.project(AX);
            }
        }
        Matrix reduced(const Condition& p, int r) const
        {
            Matrix a = A[0].topLeftCorner(r, r);
            const auto coeff = p.coefficients();
            for (int t = 1; t < terms; ++t) a += coeff[t] * A[t].topLeftCorner(r, r);
            return a;
        }
        Matrix solve(const Condition& p, int r) const
        {
            Eigen::LLT<Matrix> llt(reduced(p, r));
            if (llt.info() != Eigen::Success) throw std::runtime_error("Reduced system is not SPD");
            return llt.solve(B.topRows(r));
        }
        Candidate candidate(const Condition& p) const
        {
            Matrix z = solve(p, rank);
            Matrix sa = SA[0].leftCols(rank);
            const auto coeff = p.coefficients();
            for (int t = 1; t < terms; ++t) sa += coeff[t] * SA[t].leftCols(rank);
            Matrix residual = SB - sa * z, normalize;
            double score;
            if (energy) {
                sketch.weight(residual, p.shift);
                const Matrix H = B.topRows(rank).transpose() * z;
                Eigen::LLT<Matrix> llt((H + H.transpose()) * .5);
                if (llt.info() != Eigen::Success) throw std::runtime_error("Port transfer matrix is not SPD");
                normalize = llt.matrixU().solve(Matrix::Identity(ports, ports));
                residual = (residual * normalize).eval();
                Eigen::SelfAdjointEigenSolver<Matrix> es(residual.transpose() * residual, Eigen::EigenvaluesOnly);
                score = es.eigenvalues().maxCoeff();
            } else {
                for (int j = 0; j < ports; ++j) residual.col(j) /= m.B.col(j).norm();
                score = residual.colwise().squaredNorm().maxCoeff();
            }
            return {std::move(z), std::move(residual), std::move(normalize), score};
        }
        Matrix block_rhs(const Condition& p, const Matrix& z) const
        {
            const Matrix x = V.leftCols(rank) * z;
            return m.B - m.K0 * x - m.diagonal(p).asDiagonal() * x;
        }
        Matrix pca_rhs(const std::vector<Condition>& conditions, const std::vector<Candidate>& candidates,
            const std::vector<int>& ids, int count) const
        {
            Matrix stack(sketch.size(), ports * ids.size());
            for (std::size_t j = 0; j < ids.size(); ++j) stack.middleCols(ports * j, ports) = candidates[ids[j]].residual;
            Eigen::SelfAdjointEigenSolver<Matrix> es(stack.transpose() * stack);
            const Matrix weights = es.eigenvectors().rightCols(count);
            Matrix load = Matrix::Zero(ports, count);
            std::array<Matrix, terms> projected;
            for (auto& a : projected) a = Matrix::Zero(rank, count);
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const int i = ids[j];
                const Matrix w = candidates[i].normalize * weights.middleRows(ports * j, ports);
                load += w;
                const Matrix zw = candidates[i].z * w;
                const auto coeff = conditions[i].coefficients();
                for (int t = 0; t < terms; ++t) projected[t] += coeff[t] * zw;
            }
            // Reconstruct only the selected linear combinations, never the N x (cases*ports) residual matrix.
            Matrix rhs = m.B * load;
            for (int t = 0; t < terms; ++t) rhs -= m.apply(t, V.leftCols(rank) * projected[t]);
            return rhs;
        }
    };

    struct Record {
        int rank;
        double time;
        Stats stats;
        double point = 0., source = 0., face = 0., steady_point = 0.;
    };
    struct Run {
        Method method;
        Basis basis;
        std::vector<Record> records;
    };
    Run train(const Thermal& m, unsigned seed, Method method, int max_rank, const std::vector<Condition>& train_set)
    {
        const auto start = Clock::now();
        const bool energy = method != Method::BlockGreedy;
        Basis basis(m, max_rank, seed + 123, energy);
        Solvers solver {m};
        std::vector<Record> records;
        basis.append(solver.solve(anchor(0), m.B));
        auto record = [&] { records.push_back({basis.rank, elapsed(start), solver.stats}); };
        record();
        while (basis.rank < max_rank) {
            std::vector<Candidate> candidates;
            for (const auto& p : train_set) candidates.push_back(basis.candidate(p));
            const int best = static_cast<int>(std::max_element(candidates.begin(), candidates.end(),
                [](const auto& a, const auto& b) { return a.score < b.score; }) - candidates.begin());
            const int target = std::min(max_rank - basis.rank, 8 - basis.rank % 8);
            if (method == Method::BlockGreedy) {
                const Matrix rhs = basis.block_rhs(train_set[best], candidates[best].z).leftCols(target);
                basis.append(solver.solve(train_set[best], rhs));
            } else {
                const double shift = train_set[best].shift;
                std::vector<int> ids {best};
                if (method == Method::CrossPca) {
                    ids.clear();
                    for (int i = 0; i < static_cast<int>(train_set.size()); ++i)
                        if (train_set[i].shift == shift) ids.push_back(i);
                }
                const Matrix rhs = basis.pca_rhs(train_set, candidates, ids, std::min(4, target));
                basis.append(solver.solve(anchor(shift), rhs));
            }
            if (basis.rank % 8 == 0 || basis.rank == max_rank) record();
        }
        return {method, std::move(basis), std::move(records)};
    }
    void evaluate(const Thermal& m, std::vector<Run>& runs, const std::vector<Condition>& test_set)
    {
        Solvers solver {m};
        std::vector<Matrix> observations;
        for (const auto& run : runs) observations.push_back(m.observe(run.basis.V.leftCols(run.basis.rank)));
        for (const auto& p : test_set) {
            const Matrix ref = m.observe(solver.solve(p, m.B));
            const Vector scale = m.load_scale(p);
            for (std::size_t i = 0; i < runs.size(); ++i) for (auto& record : runs[i].records) {
                const Matrix error = observations[i].leftCols(record.rank) * runs[i].basis.solve(p, record.rank) - ref;
                const Vector bound = error.cwiseAbs() * scale;
                record.point = std::max(record.point, bound.head(6).maxCoeff());
                record.source = std::max(record.source, bound.segment(6, 2).maxCoeff());
                record.face = std::max(record.face, bound.tail(6).maxCoeff());
                if (p.shift == 0.) record.steady_point = std::max(record.steady_point, bound.head(6).maxCoeff());
            }
        }
    }
} // namespace experiment

int main(int argc, char** argv)
{
    using namespace experiment;
    try {
        if (argc > 5) throw std::invalid_argument("Usage: optimize-extraction [seed [rank [die conductivity [matching tolerance]]]]");
        const unsigned seed = argc > 1 ? static_cast<unsigned>(std::stoul(argv[1])) : 71;
        const int rank = argc > 2 ? std::stoi(argv[2]) : 64;
        const double die = argc > 3 ? std::stod(argv[3]) : 40.;
        const double tolerance = argc > 4 ? std::stod(argv[4]) : 1e-3;
        if (!(tolerance > 0. && tolerance < 1.))
            throw std::invalid_argument("Matching tolerance must be in (0, 1)");
        if (rank < 8 || rank % 8 || rank >= n || !std::isfinite(die) || die < 10.)
            throw std::invalid_argument("Rank must be a positive multiple of 8 below 122400; die conductivity must be >= 10");
        check(mhs_log_set_level(MHS_LOG_LEVEL_WARN));
        const Thermal model(die);
        const auto spectral_start = Clock::now();
        mhs::app::erom::Statistics spectral_stats;
        Condition low = anchor(0), high = anchor(0);
        low.h.fill(htc_min); high.h.fill(htc_max);
        const auto positive = mhs::app::erom::matching_shifts(
            model.matrix(low), model.matrix(high), model.mass, tolerance, spectral_stats);
        Spectrum spectrum {spectral_stats.lambda_min, spectral_stats.lambda_max, {0.}};
        spectrum.shifts.insert(spectrum.shifts.end(), positive.begin(), positive.end());
        const double spectral_seconds = elapsed(spectral_start);
        std::cerr << "Global spectrum: [" << spectrum.lower << ", " << spectrum.upper
                  << "], spectral setup " << spectral_seconds << " s; matching shifts:";
        for (double shift : spectrum.shifts) std::cerr << ' ' << shift;
        std::cerr << '\n';
        const auto train_set = conditions(seed, false, spectrum), test_set = conditions(seed + 2000, true, spectrum);
        std::vector<Run> runs;
        for (const auto method : {Method::BlockGreedy, Method::SinglePca, Method::CrossPca}) {
            std::cerr << "Training " << name(method) << '\n';
            runs.push_back(train(model, seed, method, rank, train_set));
        }
        std::cerr << "Evaluating shared held-out FOM responses\n";
        evaluate(model, runs, test_set);
        std::cout << std::setprecision(10)
                  << "seed,die,method,rank,seconds,setups,solves,iterations,setup_seconds,solve_seconds,point_K,source_K,face_K,steady_point_K,spectral_seconds,lambda_min,lambda_max,positive_shifts,matching_tolerance\n";
        for (const auto& run : runs) for (const auto& r : run.records)
            std::cout << seed << ',' << die << ',' << name(run.method) << ',' << r.rank << ',' << r.time << ','
                      << r.stats.setups << ',' << r.stats.solves << ',' << r.stats.iterations << ',' << r.stats.setup_s << ','
                      << r.stats.solve_s << ',' << r.point << ',' << r.source << ',' << r.face << ',' << r.steady_point << ','
                      << spectral_seconds << ',' << spectrum.lower << ',' << spectrum.upper << ','
                      << positive.size() << ',' << tolerance << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
