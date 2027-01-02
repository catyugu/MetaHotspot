#pragma once
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace thermo::detail {
    template <int N> class JacobiBlocks {
        using V = Eigen::Matrix<double, N, 1>;
        using M = Eigen::Matrix<double, N, N>;
        using Field = std::vector<std::array<double, N>>;
        std::vector<Eigen::Matrix<float, N, N>> inverse;
        double omega = 1;

    public:
        M weight(int i) const { return omega * inverse[i].template cast<double>(); }
        void apply(const Field& r, Field& z) const
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(r.size()); ++i)
                Eigen::Map<V>(z[i].data())
                    = omega * (inverse[i].template cast<double>() * Eigen::Map<const V>(r[i].data()));
        }

        template <class Mask, class Blocks, class Multiply>
        JacobiBlocks(const Mask& free, const Blocks& blocks, const Multiply& multiply, Field& r, Field& q)
            : inverse(free.size())
        {
            const int n = int(free.size());
            {
                std::vector<M> diag(n, M::Zero());
                blocks([&](int i, const auto& b) {
                    for (int j = 0; j < N; ++j)
                        for (int k = 0; k < N; ++k)
                            if (free[i][j] && free[i][k])
                                diag[i](j, k) += b[j][k];
                });
                for (int i = 0; i < n; ++i) {
                    M h = .5 * (diag[i] + diag[i].transpose());
                    for (int j = 0; j < N; ++j)
                        if (!free[i][j])
                            h(j, j) = 1;
                    Eigen::LLT<M> llt(h);
                    if (llt.info() != Eigen::Success)
                        throw std::runtime_error("Nonpositive nodal stiffness block");
                    M m = llt.solve(M::Identity());
                    for (int j = 0; j < N; ++j)
                        if (!free[i][j])
                            m.row(j).setZero(), m.col(j).setZero();
                    inverse[i] = m.template cast<float>();
                    if (!inverse[i].allFinite())
                        throw std::runtime_error("Invalid inverse nodal stiffness block");
                }
            }

            // Lanczos in the D metric. Store r = D q so no square root of D is needed.
            constexpr int steps = 8;
            Eigen::VectorXd alpha(steps), beta(steps - 1);
            Field previous(n), aq(n);
            std::minstd_rand random;
            bool any = false;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < N; ++j) {
                    any |= free[i][j];
                    r[i][j] = free[i][j] ? double(random()) / random.max() - .5 : 0.;
                }
            if (!any)
                return;
            auto dot = [&](const Field& a, const Field& b) {
                double sum = 0;
                for (int i = 0; i < n; ++i)
                    sum += Eigen::Map<const V>(a[i].data()).dot(Eigen::Map<const V>(b[i].data()));
                return sum;
            };
            int k = 0;
            for (; k < steps; ++k) {
                apply(r, q);
                double norm = std::sqrt(dot(r, q));
                if (!std::isfinite(norm))
                    throw std::runtime_error("Invalid Lanczos norm");
                if (k && norm <= std::numeric_limits<double>::epsilon() * alpha.head(k).maxCoeff())
                    break;
                if (norm == 0)
                    throw std::runtime_error("Degenerate Jacobi inverse");
                if (k)
                    beta[k - 1] = norm;
                for (int i = 0; i < n; ++i) {
                    Eigen::Map<V>(r[i].data()) /= norm;
                    Eigen::Map<V>(q[i].data()) /= norm;
                }
                multiply(q, aq);
                alpha[k] = dot(q, aq);
                if (!(alpha[k] > 0) || !std::isfinite(alpha[k]))
                    throw std::runtime_error("Invalid stiffness Rayleigh quotient");
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < N; ++j) {
                        double y = r[i][j];
                        r[i][j] = free[i][j] ? aq[i][j] - alpha[k] * y - norm * previous[i][j] : 0.;
                        previous[i][j] = y;
                    }
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig;
            eig.computeFromTridiagonal(alpha.head(k), beta.head(k - 1), Eigen::EigenvaluesOnly);
            if (eig.info() != Eigen::Success)
                throw std::runtime_error("Jacobi spectrum estimation failed");
            // Minimax Richardson damping on [theta/2, theta], theta is a Ritz estimate.
            omega = (4. / 3.) / eig.eigenvalues().maxCoeff();
            if (!(omega > 0) || !std::isfinite(omega))
                throw std::runtime_error("Invalid Jacobi damping");
        }
    };
    using BlockJacobi = JacobiBlocks<3>;
} // namespace thermo::detail
