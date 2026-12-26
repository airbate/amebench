import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("group_gemm expects exactly two inputs")

    a, b = inputs
    a_acc = np.asarray(a, dtype=np.float64)
    b_acc = np.asarray(b, dtype=np.float64)

    result = np.matmul(a_acc, b_acc)
    return np.array(result, dtype=np.float32, copy=True)
