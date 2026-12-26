import numpy as np


def kernel(x):
    x = np.asarray(x, dtype=np.float32)
    z = np.exp(-np.abs(x))
    out = np.where(x >= 0, x, x * z)
    out /= 1.0 + z
    return out.astype(np.float32, copy=False)
