import numpy as np


def kernel(*inputs):
    x, weight = inputs
    x64 = np.asarray(x, dtype=np.float64)
    weight64 = np.asarray(weight, dtype=np.float64)

    mean_square = np.mean(
        np.square(x64), axis=-1, keepdims=True, dtype=np.float64
    )
    normalized = x64 / np.sqrt(mean_square + 1.0e-6)
    return np.array(normalized * weight64, dtype=np.float32)
