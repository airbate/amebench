import numpy as np

_TOP_K = 3


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("top_k expects exactly one input")

    x = np.asarray(inputs[0], dtype=np.float32)
    if x.ndim < 1:
        raise ValueError("top_k requires an input with at least one dimension")

    width = x.shape[-1]
    if width < _TOP_K:
        raise ValueError("the last dimension must contain at least k elements")

    partitioned = np.partition(x, width - _TOP_K, axis=-1)
    candidates = partitioned[..., -_TOP_K:]
    ordered = np.sort(candidates, axis=-1)[..., ::-1]
    return np.array(ordered, dtype=np.float32, order="C", copy=True)
