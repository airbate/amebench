import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("mla_kv_compression expects exactly two inputs")
    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)
    return np.matmul(a, b, dtype=np.float32)
