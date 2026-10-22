
#pragma once

#include <array>
#include <cstddef>

/**
 * D-dimensional storage. The size of each axis is specified as a template parameter.
 */
template <typename T, std::size_t... dims>
class Tensor {
    static_assert(sizeof...(dims) > 0, "Tensor requires at least one dimension.");
    static_assert(((dims > 0) && ...), "The size of each axis must be greater than zero.");

public:
    typedef T data_type;  // Data type.

    constexpr static std::size_t rank = sizeof...(dims);  // Number of dimensions.
    constexpr static std::size_t size = (dims * ...);     // Total number of elements.

    constexpr static std::array<std::size_t, rank> extents = { dims... }; // Size of each axis.

    // strides[axis] indicates how many elements to move when the index along the given axis increases by 1.
    constexpr static std::array<std::size_t, rank> strides = [] {
        std::array<std::size_t, rank> result {};
        std::size_t stride = 1;
        for (std::size_t axis = rank; axis > 0; axis--) {
            result[axis - 1] = stride;
            stride *= extents[axis - 1];
        }
        return result;
    }();

protected:
    // D-dimensional data stored linearly in row-major order.
    std::array<T, size> m_data {};

public:
    constexpr Tensor() = default;
    constexpr explicit Tensor(const std::array<T, size> &data) : m_data(data) {}

    /* Converts a D-dimensional index into a linear offset. In the 2D case, id[0] is the row and id[1] is the column. */
    std::size_t index2offset(const std::array<std::size_t, rank> &id) const {
        std::size_t offset = 0;
        for (std::size_t axis = 0; axis < rank; axis++) {
            offset += id[axis] * strides[axis];
        }
        return offset;
    }

    const T &at(const std::size_t &offset) const {
        return m_data[offset];
    }

    T &at(const std::size_t &offset) {
        return m_data[offset];
    }
};
