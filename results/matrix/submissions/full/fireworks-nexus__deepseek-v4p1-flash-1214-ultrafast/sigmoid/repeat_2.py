import numpy as np


def kernel(*inputs):
    x = inputs[0]
    x64 = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x64))
    denom = 1.0 + e
    result = np.where(x64 >= 0.0, 1.0 / denom, e / denom)
    return result.astype(np.float32)
