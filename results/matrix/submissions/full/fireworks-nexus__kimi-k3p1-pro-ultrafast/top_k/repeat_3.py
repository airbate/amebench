import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0])
    k = 3

    if x.ndim == 0:
        raise ValueError("top_k requires at least one dimension")
    if x.shape[-1] < k:
        raise ValueError("k must not exceed the size of the last dimension")

    sorted_x = np.sort(x, axis=-1, kind="stable")
    largest = sorted_x[..., -k:][..., ::-1]
    return np.array(largest, dtype=np.float32, copy=True, order="C")
