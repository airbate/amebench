import numpy as np

_EPS = 1.0e-6


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("rms_norm expects exactly two inputs: x and weight")

    x, weight = inputs
    x64 = np.asarray(x, dtype=np.float64)
    weight64 = np.asarray(weight, dtype=np.float64)

    if x64.ndim < 1:
        raise ValueError("x must have at least one dimension")
    if weight64.ndim != 1:
        raise ValueError("weight must be one-dimensional")
    if x64.shape[-1] == 0:
        raise ValueError("the normalized dimension must be non-empty")
    if weight64.shape[0] != x64.shape[-1]:
        raise ValueError("weight length must match the last dimension of x")

    mean_square = np.mean(np.square(x64), axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_square + _EPS)
    out = (x64 * inv_rms) * weight64
    return np.asarray(out, dtype=np.float32)
