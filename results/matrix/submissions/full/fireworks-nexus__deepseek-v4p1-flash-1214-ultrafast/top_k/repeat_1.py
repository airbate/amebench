import numpy as np

_K = 3


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("top_k expects exactly one input array")

    x = np.asarray(inputs[0])
    if x.ndim < 1 or x.shape[-1] < _K:
        raise ValueError("input last dimension must be at least k")

    kth = x.shape[-1] - _K
    selected = np.partition(x, kth, axis=-1)[..., -_K:]
    ordered = np.sort(selected, axis=-1)[..., ::-1]
    return np.ascontiguousarray(ordered, dtype=np.float32)
