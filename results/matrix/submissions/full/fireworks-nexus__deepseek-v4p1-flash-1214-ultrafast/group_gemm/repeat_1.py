import numpy as np

def kernel(*inputs):
    a, b = inputs
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    groups = a.shape[0]
    m = a.shape[1]
    n = b.shape[2]

    out = np.empty((groups, m, n), dtype=np.float32)
    for g in range(groups):
        out[g] = np.matmul(a[g], b[g])

    return out
