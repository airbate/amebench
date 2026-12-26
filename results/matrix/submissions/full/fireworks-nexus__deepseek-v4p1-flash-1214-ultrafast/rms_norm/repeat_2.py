import numpy as np

_EPS = 1.0e-6


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float64)
    weight = np.asarray(inputs[1], dtype=np.float64)

    mean_square = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_square + _EPS)
    result = x * inv_rms * weight

    return np.asarray(result, dtype=np.float32)
