import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("matmul_bf16 expects exactly two inputs")

    a, b = inputs
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul_bf16 inputs must be two-dimensional")
    if a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix shapes")

    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)

    out = np.empty((a.shape[0], b.shape[1]), dtype=np.float32)
    np.matmul(a32, b32, out=out)
    return out
