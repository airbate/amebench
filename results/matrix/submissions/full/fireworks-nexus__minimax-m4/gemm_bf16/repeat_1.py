import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemm_bf16 expects exactly two inputs")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    result = np.matmul(a, b)
    return np.array(result, dtype=np.float32, copy=True)
