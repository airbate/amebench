import numpy as np


def _bf16_rne(x):
    """Round a float32 array to bfloat16 precision using round-to-nearest-even.

    Returns a new float32 array whose values are exactly representable in
    bfloat16 (NaN payloads are preserved untouched).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)

    # NaN detection: exponent all ones and nonzero mantissa.
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)

    # RNE: add 0x7FFF plus the low bit of the kept half, then truncate.
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)

    out_u = np.where(is_nan, u, rounded)
    return out_u.view(np.float32)


def kernel(table, indices):
    """
    embedding_lookup

    Parameters
    ----------
    table : NumPy array of shape (num_rows, num_features), bfloat16 values
            stored in a float32 container.
    indices : NumPy array of int32 token indices, each in-bounds for axis 0.

    Returns
    -------
    out : new float32 array of shape indices.shape + table.shape[1:],
          containing gathered rows quantized to bfloat16 (RNE).
    """
    t = np.asarray(table, dtype=np.float32)
    idx = np.asarray(indices)

    if idx.ndim == 0:
        idx = idx.reshape(1)

    # General path: works for any table shape (R, F...) and any indices shape.
    idx_int = idx.astype(np.intp, copy=False)

    # np.take always returns a fresh copy (never a view of the input).
    rows = np.take(t, idx_int, axis=0)

    # Values are already bfloat16-quantized, so RNE is a no-op on well-formed
    # inputs, but applying it guarantees the declared output dtype semantics
    # for any float32 values that may arrive.
    out = _bf16_rne(rows)

    return np.ascontiguousarray(out, dtype=np.float32)
