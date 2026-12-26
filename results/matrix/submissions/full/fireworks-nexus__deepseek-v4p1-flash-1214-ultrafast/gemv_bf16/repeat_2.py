import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemv_bf16 expects exactly two inputs")
    a_in, b_in = inputs
    a = np.asarray(a_in, dtype=np.float64)
    b = np.asarray(b_in, dtype=np.float64)

    if a.ndim == 1:
        if b.ndim != 2:
            raise ValueError("b must be 2D when a is 1D")
        if a.shape[0] != b.shape[0]:
            raise ValueError("inner dimensions must match")
        n = b.shape[1]
        out = np.empty((1, n), dtype=np.float32)
        for j in range(n):
            acc = 0.0
            for k in range(a.shape[0]):
                acc += a[k] * b[k, j]
            out[0, j] = np.float32(acc)
        return out

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be 2D")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner dimensions must match")

    m = a.shape[0]
    n = b.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for k in range(a.shape[1]):
                acc += a[i, k] * b[k, j]
            out[i, j] = np.float32(acc)
    return out
