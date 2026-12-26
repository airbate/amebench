import numpy as np


def kernel(*inputs):
    a, b = inputs
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return np.matmul(a, b, dtype=np.float32)
