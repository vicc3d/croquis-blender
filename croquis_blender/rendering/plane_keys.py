"""Private utilities for deduplicating small signed-integer row keys."""
from __future__ import annotations

import numpy as np


_PACK_LIMIT = 1 << 63
_UINT64_MASK = (1 << 64) - 1


def unique_rows_int64(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lexicographically sorted unique int64 rows and their indices.

    For bounded spans, rows are encoded as mixed-radix unsigned integers and
    sorted once. The Python-integer span calculation prevents overflow when
    the input contains extreme int64 values. Inputs whose full keyspace would
    exceed the signed 63-bit packed range use NumPy's axis implementation.
    """
    rows = np.asarray(keys, dtype=np.int64)
    if rows.ndim != 2:
        raise ValueError("keys must be a two-dimensional int64 array")
    count, columns = rows.shape
    if count == 0:
        return rows.copy(), np.empty(0, dtype=np.int64)
    if columns == 0:
        return np.empty((1, 0), dtype=np.int64), np.zeros(count, dtype=np.int64)

    minimum = [int(value) for value in rows.min(axis=0)]
    maximum = [int(value) for value in rows.max(axis=0)]
    spans = [hi - lo + 1 for lo, hi in zip(minimum, maximum)]
    keyspace = 1
    for span in spans:
        keyspace *= span
        if keyspace > _PACK_LIMIT:
            unique, inverse = np.unique(rows, axis=0, return_inverse=True)
            return unique, inverse.astype(np.int64, copy=False)

    # Unsigned subtraction represents each nonnegative offset exactly, even
    # when a column's minimum is negative. The Python bound above guarantees
    # every offset and the final mixed-radix code fit in 63 bits.
    packed = np.zeros(count, dtype=np.uint64)
    for column, (lo, span) in enumerate(zip(minimum, spans)):
        offset = rows[:, column].astype(np.uint64)
        offset -= np.uint64(lo & _UINT64_MASK)
        packed *= np.uint64(span)
        packed += offset

    order = np.argsort(packed, kind="stable")
    sorted_codes = packed[order]
    first = np.empty(count, dtype=bool)
    first[0] = True
    first[1:] = sorted_codes[1:] != sorted_codes[:-1]
    unique_rows = rows[order[first]].copy()
    inverse = np.empty(count, dtype=np.int64)
    inverse[order] = np.cumsum(first, dtype=np.int64) - 1
    return unique_rows, inverse
