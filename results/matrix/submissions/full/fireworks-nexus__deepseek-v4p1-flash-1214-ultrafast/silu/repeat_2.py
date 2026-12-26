import numpy as np

def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float64)
    e = np.exp(-np.abs(x))
    sigmoid = np.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
    y = x * sigmoid
    y = np.where(np.isneginf(x), 0.0, y)
    return np.asarray(y, dtype=np.float32)
