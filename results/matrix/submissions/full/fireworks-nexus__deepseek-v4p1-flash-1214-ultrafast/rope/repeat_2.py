import numpy as np


def _align_table(table, x_ndim, half):
    table = np.asarray(table)
    if table.ndim == 2 and x_ndim >= 2:
        if x_ndim == 2:
            return table
        return table.reshape((1, table.shape[0]) + (1,) * (x_ndim - 3) + (table.shape[1],))
    if table.ndim == x_ndim:
        return table
    if table.ndim == 1 and x_ndim >= 2:
        return table.reshape((1,) * (x_ndim - 1) + (half,))
    return table


def kernel(*inputs):
    x, cos, sin = inputs
    x = np.asarray(x)
    cos = np.asarray(cos)
    sin = np.asarray(sin)

    if x.ndim < 1:
        raise ValueError("x must have at least one dimension")

    dim = x.shape[-1]
    if dim % 2 != 0:
        raise ValueError("last dimension of x must be even")

    half = dim // 2
    x1 = x[..., :half].astype(np.float64, copy=False)
    x2 = x[..., half:].astype(np.float64, copy=False)

    c = _align_table(cos, x.ndim, half).astype(np.float64, copy=False)
    s = _align_table(sin, x.ndim, half).astype(np.float64, copy=False)

    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s

    out = np.concatenate((out1, out2), axis=-1)
    return np.asarray(out, dtype=np.float32)
