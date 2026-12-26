import numpy as np

def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("silu expects exactly one input")
    x = np.asarray(inputs[0], dtype=np.float64)
    e = np.exp(-np.abs(x))
    sigmoid = np.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
    out = x * sigmoid
    out = np.where(np.isneginf(x), 0.0, out)
    return np.asarray(out, dtype=np.float32)
