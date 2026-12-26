import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("softmax expects exactly one input")

    x = np.asarray(inputs[0])
    if x.ndim == 0:
        raise ValueError("softmax requires at least one dimension")
    if x.shape[-1] == 0:
        return np.zeros(x.shape, dtype=np.float32)

    work = np.array(x, dtype=np.float64, copy=True)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        maximum = np.max(work, axis=-1, keepdims=True)
        work -= maximum
        np.exp(work, out=work)
        normalizer = np.sum(work, axis=-1, keepdims=True, dtype=np.float64)
        work /= normalizer

    return work.astype(np.float32, copy=True)
