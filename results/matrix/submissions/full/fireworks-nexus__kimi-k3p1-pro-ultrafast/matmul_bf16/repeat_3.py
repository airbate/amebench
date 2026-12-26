import numpy as np


def kernel(*inputs):
    a, b = inputs
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    out = np.matmul(a, b)
    return np.array(out, dtype=np.float32, copy=True)
