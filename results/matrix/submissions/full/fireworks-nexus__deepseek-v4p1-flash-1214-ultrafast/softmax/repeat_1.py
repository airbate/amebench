import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    x64 = x.astype(np.float64, copy=False)
    max_val = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - max_val
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    result = exp_vals / denom
    return np.asarray(result, dtype=np.float32)
