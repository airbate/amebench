import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise TypeError("mla_q_projection expects exactly two inputs")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    out = np.matmul(a, b)
    return np.asarray(out, dtype=np.float32)
