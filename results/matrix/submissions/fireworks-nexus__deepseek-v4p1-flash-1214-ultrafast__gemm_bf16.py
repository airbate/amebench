import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemm_bf16 expects exactly two inputs")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("gemm_bf16 expects two-dimensional matrices")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner matrix dimensions must match")

    out = np.matmul(a, b)
    return np.array(out, dtype=np.float32, copy=True)
