import numpy as np


def kernel(*inputs):
    a, b = inputs
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    out = np.matmul(a64, b64)
    return np.asarray(out, dtype=np.float32).copy()
