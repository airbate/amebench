import numpy as np

_K = 3


def kernel(*inputs):
    x = inputs[0]
    if x.shape[-1] < _K:
        raise ValueError("last dimension must be at least k")

    ordered = np.sort(x, axis=-1, kind="stable")
    values = ordered[..., -_K:][..., ::-1]
    return np.array(values, dtype=np.float32, copy=True)
