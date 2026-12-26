import numpy as np


def kernel(*inputs):
    a, b = inputs
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    result = np.matmul(a64, b64)
    return np.asarray(result, dtype=np.float32).copy()
