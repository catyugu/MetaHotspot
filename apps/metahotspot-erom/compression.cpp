#include "extraction.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mhs::app::erom {
    Matrix compress_snapshots(const core::Vector<Vector>& snapshots, double tolerance)
    {
        const auto n = snapshots.front().size();
        const double scale = std::sqrt(static_cast<double>(n));
        Matrix centered(n, static_cast<Eigen::Index>(snapshots.size()) + 1);
        centered.col(0).setConstant(1 / scale);
        Eigen::Index count = 1;
        for (const auto& response : snapshots) {
            Vector column = response.array() - response.mean();
            const double norm = column.norm();
            if (norm > std::numeric_limits<double>::epsilon() * response.norm())
                centered.col(count++) = column / norm;
        }
        centered.conservativeResize(Eigen::NoChange, count);
        Matrix result = Matrix::Ones(n, 1);
        if (count > 1 && n > 1) {
            // The first QR column fixes the uniform mode. The remaining triangular
            // block represents centered responses in its orthogonal complement.
            Eigen::HouseholderQR<Matrix> qr(centered);
            const auto r = std::min(n - 1, count - 1);
            const Matrix triangular = qr.matrixQR().block(1, 1, r, count - 1)
                                          .template triangularView<Eigen::Upper>();
            Eigen::JacobiSVD<Matrix> svd(triangular, Eigen::ComputeThinU);
            if (svd.info() != Eigen::Success)
                throw std::runtime_error("response SVD did not converge");
            const auto& values = svd.singularValues();
            Eigen::Index keep = 0;
            while (keep < values.size() && values[keep] > 0 && values[keep] >= tolerance * values[0])
                ++keep;
            Matrix left = Matrix::Zero(n, keep + 1);
            left(0, 0) = 1;
            left.block(1, 1, r, keep) = svd.matrixU().leftCols(keep);
            result = qr.householderQ() * left;
            result *= scale;
            result.col(0).setOnes();
        }
        // All columns have the same norm; the first is exactly one in every cell.
        if (!result.allFinite()
            || ((result.transpose() * result) / static_cast<double>(n)
                    - Matrix::Identity(result.cols(), result.cols()))
                       .cwiseAbs()
                       .maxCoeff()
                > 1e-8)
            throw std::runtime_error("invalid reduced basis orthogonality");
        return result;
    }
} // namespace mhs::app::erom
