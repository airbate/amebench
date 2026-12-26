import numpy as np

def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    e = np.exp(-np.abs(x))
    one = np.float32(1.0)
    denom = one + e
    pos = one / denom
    neg = e / denom
    out = np.where(x >= 0, pos, neg)
    return np.asarray(out, dtype=np.float32)
