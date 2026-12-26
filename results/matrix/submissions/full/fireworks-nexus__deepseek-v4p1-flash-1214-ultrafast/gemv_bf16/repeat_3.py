import numpy as np


def kernel(*inputs):
    a, b = inputs
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    if a_arr.ndim == 1:
        a_arr = a_arr.reshape(1, -1)
    if b_arr.ndim == 1:
        b_arr = b_arr.reshape(-1, 1)

    m, k = a_arr.shape
    k_b, n = b_arr.shape
    if k != k_b:
        raise ValueError("Incompatible shapes for matrix-vector product")

    out = np.empty((m, n), dtype=np.float32)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += float(a_arr[i, p]) * float(b_arr[p, j])
            out[i, j] = np.float32(acc)

    return out
