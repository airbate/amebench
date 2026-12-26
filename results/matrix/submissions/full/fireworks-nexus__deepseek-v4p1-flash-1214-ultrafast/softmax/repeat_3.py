import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    max_x = np.max(x, axis=-1, keepdims=True)
    shifted = x - max_x
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=-1, keepdims=True)
    out = exp_x / denom
    return np.asarray(out, dtype=np.float32)
