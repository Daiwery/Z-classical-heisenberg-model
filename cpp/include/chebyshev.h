
#pragma once

#include "tensor.h"

/**
 * D-dimensional Chebyshev polynomial series:
 * sum_{ij...k} c_{ij...k} T_i(x) T_j(y) ... T_k(z).
 */
template <std::size_t... dims>
class ChebyshevSeries final : public Tensor<double, dims...> {
public:
    typedef Tensor<double, dims...> Base;

    constexpr static std::size_t rank = Base::rank;
    constexpr static std::size_t size = Base::size;

    constexpr static std::array<std::size_t, rank> extents = Base::extents;
    constexpr static std::array<std::size_t, rank> strides = Base::strides;

public:
    constexpr ChebyshevSeries() = default;
    constexpr explicit ChebyshevSeries(const std::array<double, size> &data) : Base(data) {}

public:
    /* Evaluates the series at point x using the Clenshaw algorithm. */
    double eval(const std::array<double, rank> &x) const {
        return eval_impl<rank>(x, 0);
    }

private:
    /**
     * Performs dim-dimensional summation starting from m_data[offset].
     *
     * For example:
     * sum_ij c_ij T_i(x) T_j(y) = eval_impl<2>({x, y}, 0),
     * while
     * sum_j c_ij T_j(y) = eval_impl<1>({y}, strides[0] * i).
     *
     * The computation uses recursion:
     * sum_ij c_ij T_i(x) T_j(y)
     *   = sum_i (sum_j c_ij T_j(y)) T_i(x)
     *   = sum_i eval_impl<1>({y}, strides[0] * i) T_i(x).
     */
    template <std::size_t dim>
    double eval_impl(const std::array<double, rank> &x, std::size_t offset) const {
        if constexpr (dim == 0) {
            return this->m_data[offset];
        } else {
            constexpr std::size_t axis = rank - dim;

            if constexpr (extents[axis] == 1) {
                return eval_impl<dim - 1>(x, offset);
            } else {
                double b1 = 0.0;
                double b2 = 0.0;

                for (std::size_t k = extents[axis] - 1; k > 0; --k) {
                    const double c  = eval_impl<dim - 1>(x, offset + k * strides[axis]);
                    const double b0 = 2.0 * x[axis] * b1 - b2 + c;

                    b2 = b1;
                    b1 = b0;
                }

                return x[axis] * b1 - b2 + eval_impl<dim - 1>(x, offset);
            }
        }
    }
};
