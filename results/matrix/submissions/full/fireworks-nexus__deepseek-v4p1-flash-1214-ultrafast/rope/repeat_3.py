import numpy as np


def _reshape_table(table, x_shape):
    table = np.asarray(table)
    n = len(x_shape)
    half = x_shape[-1] // 2

    if table.ndim == 2 and n >= 3:
        return table.reshape((1,) * (n - 3) + (table.shape[0], 1, table.shape[1]))

    if table.ndim == 1:
        if table.shape[0] == half:
            return table.reshape((1,) * (n - 1) + (half,))
        if n >= 3 and table.shape[0] == x_shape[-3]:
            return table.reshape((1,) * (n - 3) + (table.shape[0], 1, 1))

    target = x_shape[:-1] + (half,)
    try:
        np.broadcast_shapes(table.shape, target)
        return table
    except ValueError:
        if table.ndim == n - 1 and n >= 3:
            return table.reshape(table.shape[:-1] + (1, table.shape[-1]))
        raise


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("rope expects exactly three inputs: x, cos, sin")

    x, cos, sin = inputs
    x = np.asarray(x)

    if x.ndim < 1 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have an even last dimension")

    half = x.shape[-1] // 2
    c = _reshape_table(cos, x.shape)
    s = _reshape_table(sin, x.shape)

    x64 = x.astype(np.float64, copy=False)
    c64 = np.asarray(c, dtype=np.float64)
    s64 = np.asarray(s, dtype=np.float64)

    x1 = x64[..., :half]
    x2 = x64[..., half:]

    out = np.empty(x.shape, dtype=np.float32)
    out[..., :half] = x1 * c64 - x2 * s64
    out[..., half:] = x2 * c64 + x1 * s64
    return out
