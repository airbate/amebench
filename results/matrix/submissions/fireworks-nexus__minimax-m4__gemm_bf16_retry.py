import numpy as np


def kernel(*inputs):
    a, b = inputs
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    result = np.matmul(a32, b32)
    return np.array(result, dtype=np.float32, copy=True)
