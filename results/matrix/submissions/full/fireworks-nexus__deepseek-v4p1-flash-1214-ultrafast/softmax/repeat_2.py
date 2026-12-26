import numpy as np


def kernel(*inputs):
    x = inputs[0]
    values = np.array(x, dtype=np.float64, copy=True)
    maxima = np.max(values, axis=-1, keepdims=True)
    values -= maxima
    np.exp(values, out=values)
    totals = np.sum(values, axis=-1, keepdims=True, dtype=np.float64)
    values /= totals
    return np.array(values, dtype=np.float32, copy=True)
