"""
Utilities for working with .dat files.

The expected .dat format is:

----------
#:x y z    <- optional header
1 2 3      |
4 5 6      | <- first data block
7 8 9      |

           <- blank lines separate data blocks
7 8 9      |
10 11 1    | <- second data block
3 4 5      |
----------

The data shape excludes the column dimension.

In the example above, there are three columns and the
data shape is (2, 3), representing two blocks of three rows.

Only 1D and 2D data shapes are supported.

The parse() function returns a dictionary:
    {column_name: np.ndarray}

For a single block, each array is 1D.
For multiple blocks, each array is 2D.
"""
import itertools
import numpy as np
from typing import Iterable


def parse_line(line):
    """
    Split a line into elements and convert numeric values to floats.

    Returns None if the line is empty.
    """
    values = []

    for element in line.split():
        try:
            element = float(element)
        except ValueError:
            pass

        values.append(element)

    return values or None


def try_parse_names(line, start="#:"):
    """
    Attempt to parse a header line.

    A header must begin with 'start'.

    Returns a list of column names if the line is a header, or None otherwise.
    """
    if line.startswith(start):
        return line[len(start):].split()

    return None


def parse_block(lines):
    """
    Parse a single .dat block from an iterator.

    Returns the data organized by columns.
    """
    rows = []

    for line in lines:
        values = parse_line(line)

        if values is None:
            if rows:
                break
            continue

        if rows and len(values) != len(rows[0]):
            raise ValueError("Inconsistent number of columns within a block.")

        rows.append(values)

    if not rows:
        return []

    return [list(column) for column in zip(*rows)]


def dat2np(filename, start="#:"):
    """
    Read a .dat file into a dictionary of NumPy arrays.

    Example:
        #:x y z
        1 2 3
        4 5 6
        7 8 9

    Result:
        {
            'x': np.array([1., 4., 7.]),
            'y': np.array([2., 5., 8.]),
            'z': np.array([3., 6., 9.])
        }

    For a single data block, each array has shape (rows,).
    For multiple blocks, each array has shape (blocks, rows).

    If no header is present, column names are generated automatically: col_0, col_1, etc.

    Only 1D and 2D arrays are supported.
    """
    with open(filename, "r") as file:
        lines = iter(file)

        try:
            first_line = next(lines)
        except StopIteration:
            return {}

        names = try_parse_names(first_line, start)

        if names is None:
            lines = itertools.chain([first_line], lines)

        blocks = []

        while True:
            block = parse_block(lines)
            if not block:
                break
            blocks.append(block)

    if not blocks:
        return {}

    ncols = len(blocks[0])

    if names is None:
        names = [f"col_{i}" for i in range(ncols)]

    if len(names) != ncols or len(set(names)) != ncols:
        raise ValueError("Invalid column names.")

    if any(len(block) != ncols for block in blocks):
        raise ValueError("Inconsistent number of columns.")

    result = {}

    for i, name in enumerate(names):
        column_blocks = [np.asarray(block[i]) for block in blocks]

        if len(column_blocks) == 1:
            result[name] = column_blocks[0]
        elif all(b.shape == column_blocks[0].shape for b in column_blocks):
            result[name] = np.stack(column_blocks)
        else:
            array = np.empty(len(column_blocks), dtype=object)
            array[:] = column_blocks
            result[name] = array

    return result


def np2dat(filename, data: dict, start="#:"):
    """
    Write a dictionary of NumPy arrays to a .dat file.

    Dictionary keys are used as column names.

    Supported array shapes:
        (rows,)         for a single data block
        (blocks, rows)  for multiple data blocks

    All arrays must have the same shape.
    Only 1D and 2D arrays are supported.

    """
    if not data:
        raise ValueError("Data dictionary is empty.")

    names = list(data.keys())
    arrays = [np.asarray(value) for value in data.values()]

    shape = arrays[0].shape

    if any(array.shape != shape for array in arrays):
        raise ValueError("All columns must have the same shape.")

    with open(filename, "w") as file:
        file.write(start + " ".join(names) + "\n")

        if len(shape) == 1:
            for row in zip(*arrays):
                file.write(" ".join(map(str, row)) + "\n")
            return

        if len(shape) == 2:
            for j in range(shape[0]):
                if j > 0:
                    file.write("\n")

                for row in zip(*(array[j] for array in arrays)):
                    file.write(" ".join(map(str, row)) + "\n")
            return

        raise ValueError(f"Dimensions greater than 2 are not allowed: ndim={len(shape)}")