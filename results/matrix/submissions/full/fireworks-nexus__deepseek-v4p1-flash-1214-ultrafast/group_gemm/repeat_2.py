import numpy as np


def kernel(*inputs):
    a, b = inputs
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    result = np.matmul(a, b)
    return np.array(result, dtype=np.float32, copy=True)
