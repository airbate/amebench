import numpy as np


def kernel(*inputs):
    a, b = inputs
    groups = a.shape[0]
    m = a.shape[1]
    n = b.shape[2]
    out = np.empty((groups, m, n), dtype=np.float32)
    for g in range(groups):
        np.matmul(a[g], b[g], out=out[g])
    return out
