#include "model/erom.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mhs::model {
    namespace {
        void require(bool valid, const char* message)
        {
            if (!valid)
                throw std::invalid_argument(std::string("EROM: ") + message);
        }

        bool finite(std::span<const double> values)
        {
            return std::ranges::all_of(values, [](double x) { return std::isfinite(x); });
        }
    } // namespace

    void validate_erom(const Erom& e)
    {
        const auto n = e.K.rows(), nf = e.Vb.rows();
        require(n > 0 && e.K.cols() == n && e.C.rows() == n && e.C.cols() == n, "invalid K/C dimensions");
        require(e.B.rows() == n && e.B.cols() == e.sources.size() && e.L.rows() == e.outputs.size() && e.L.cols() == n
                && e.Vb.cols() == n && nf == e.facets.size() && nf == e.R.size() && nf < core::invalid_id,
            "invalid B/L/Vb dimensions");
        for (const auto* matrix : {&e.K, &e.C, &e.B, &e.L, &e.Vb})
            for (std::size_t i = 0; i < matrix->rows(); ++i)
                require(finite(matrix->row(i)), "nonfinite matrix entry");
        for (const auto* matrix : {&e.K, &e.C})
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < i; ++j)
                    require(std::abs((*matrix)(i, j) - (*matrix)(j, i))
                            <= 1e-12 * std::max({1.0, std::abs((*matrix)(i, j)), std::abs((*matrix)(j, i))}),
                        "K and C must be symmetric");
        for (std::size_t i = 0; i < n; ++i)
            require(e.C(i, i) > 0 && e.K(i, i) >= 0, "invalid capacity or stiffness diagonal");
        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        const auto order = static_cast<Eigen::Index>(n);
        const Eigen::Map<const Dense> C(e.C.data(), order, order), K(e.K.data(), order, order);
        require(C.llt().info() == Eigen::Success, "C must be positive definite");
        Dense shifted = K;
        const double scale = K.cwiseAbs().maxCoeff();
        if (scale > 0) {
            shifted.diagonal().array() += 1e-10 * scale;
            require(shifted.llt().info() == Eigen::Success, "K must be positive semidefinite");
        }
        require(std::isfinite(e.reference_temperature), "invalid reference temperature");
        require(finite(e.extent) && std::ranges::all_of(e.extent, [](double x) { return x > 0; }),
            "invalid local AABB extent");
        for (std::size_t i = 0; i < nf; ++i)
            require(e.Vb(i, 0) == 1, "first basis column must be the uniform temperature mode");
        for (std::size_t j = 0; j < e.B.cols(); ++j)
            require(std::abs(e.B(0, j) - 1) <= 1e-12, "source must represent unit total power");
        require(e.f.size() == n && finite(e.f), "invalid fixed load");
        require(e.output_offset.size() == e.outputs.size() && finite(e.output_offset), "invalid output offset");
        for (const auto& facet : e.facets) {
            require(static_cast<unsigned>(facet.axis) < 3 && (facet.normal == -1 || facet.normal == 1)
                    && std::isfinite(facet.coordinate) && finite(facet.bounds) && positive_rect(facet.bounds)
                    && std::isfinite(facet.area()) && facet.area() > 0,
                "invalid exterior facet geometry");
            const auto axis = static_cast<std::size_t>(facet.axis);
            const auto [u, v] = tangential_axes(facet.axis);
            const double plane = facet.normal < 0 ? 0 : e.extent[axis];
            require(std::abs(facet.coordinate - plane) <= geometry_eps && facet.bounds[0] >= -geometry_eps
                    && facet.bounds[1] <= e.extent[u] + geometry_eps && facet.bounds[2] >= -geometry_eps
                    && facet.bounds[3] <= e.extent[v] + geometry_eps,
                "facet must lie on the local AABB");
        }
        require(finite(e.R) && std::ranges::all_of(e.R, [](double x) { return x > 0; }),
            "half-cell resistance must be positive and finite");
        FacetId end = 0;
        for (const auto& surface : e.surfaces) {
            require(!surface.name.empty() && std::isfinite(surface.minimum) && std::isfinite(surface.maximum)
                    && surface.minimum > 0 && surface.maximum >= surface.minimum,
                "invalid HTC surface");
            require(surface.begin == end && surface.end > end && surface.end <= nf, "invalid surface facet range");
            end = surface.end;
        }
        require(end == nf, "surface ranges must partition all facets");
        for (const auto& s : e.sources)
            require(!s.name.empty(), "invalid source");
        for (const auto& o : e.outputs)
            require(!o.name.empty() && (!o.point || finite(*o.point)), "invalid temperature output");
    }
} // namespace mhs::model
