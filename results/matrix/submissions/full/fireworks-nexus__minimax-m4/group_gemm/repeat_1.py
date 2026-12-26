import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("group_gemm expects exactly two inputs")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("inputs must have at least one dimension")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("incompatible matrix dimensions")

    return np.matmul(a, b).astype(np.float32, copy=False)
