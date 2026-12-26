import numpy as np


def kernel(*inputs):
    a, b = inputs
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    out = np.matmul(a32, b32)
    return np.array(out, dtype=np.float32, copy=True)
