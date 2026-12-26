import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float64)

    if x.ndim == 0:
        return np.ones((), dtype=np.float32)
    if x.shape[-1] == 0:
        return np.empty(x.shape, dtype=np.float32)

    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    exp_x /= np.sum(exp_x, axis=-1, keepdims=True)
    return exp_x.astype(np.float32)
