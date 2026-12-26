import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("silu expects exactly one input")

    x = np.asarray(inputs[0], dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        e = np.exp(-np.abs(x))
        denom = 1.0 + e
        sigmoid = np.where(x >= 0.0, 1.0 / denom, e / denom)
        y = x * sigmoid

    return np.array(y, dtype=np.float32, copy=True)
