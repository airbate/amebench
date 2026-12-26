import numpy as np


def kernel(x, weight):
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)

    mean_square = np.mean(x64 * x64, axis=-1, keepdims=True)
    normalized = x64 / np.sqrt(mean_square + 1.0e-6)
    out = normalized * w64

    return out.astype(np.float32, copy=True)
