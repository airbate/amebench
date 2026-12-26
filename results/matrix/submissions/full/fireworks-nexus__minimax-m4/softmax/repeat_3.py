import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("softmax expects exactly one input")

    x = np.asarray(inputs[0])
    if x.ndim < 1:
        raise ValueError("softmax requires an input with a last dimension")

    if x.shape[-1] == 0:
        return np.empty(x.shape, dtype=np.float32)

    values = np.asarray(x, dtype=np.float64)
    max_values = np.max(values, axis=-1, keepdims=True)
    shifted = values - max_values
    exp_values = np.exp(shifted)
    normalizer = np.sum(exp_values, axis=-1, keepdims=True, dtype=np.float64)
    result = exp_values / normalizer

    return np.array(result, dtype=np.float32, copy=True)
