import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("softmax expects exactly one input")

    x = np.asarray(inputs[0], dtype=np.float64)
    if x.ndim == 0:
        raise ValueError("softmax requires an input with a last dimension")
    if x.shape[-1] == 0:
        return np.zeros(x.shape, dtype=np.float32)

    maximum = np.max(x, axis=-1, keepdims=True)
    weights = np.exp(x - maximum)
    normalizer = np.sum(weights, axis=-1, keepdims=True, dtype=np.float64)
    return (weights / normalizer).astype(np.float32, copy=True)
