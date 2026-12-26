import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemm_bf16 expects exactly two inputs: a and b")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("gemm_bf16 expects 2D matrices a and b")

    m, k_a = a.shape
    k_b, n = b.shape
    if k_a != k_b:
        raise ValueError("inner dimensions of a and b must match")

    out = np.zeros((m, n), dtype=np.float32)
    for k in range(k_a):
        out += a[:, k:k + 1] * b[k:k + 1, :]

    return out
