import numpy as np

_TOP_K = 3


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("top_k expects exactly one input")

    x = np.asarray(inputs[0])
    if x.ndim < 1:
        raise ValueError("top_k requires an input with a last dimension")

    k = _TOP_K
    n = x.shape[-1]
    if k < 0 or k > n:
        raise ValueError("k must be between 0 and the last dimension")

    output_shape = x.shape[:-1] + (k,)
    if k == 0:
        return np.zeros(output_shape, dtype=np.float32)

    split = n - k
    partitioned = np.partition(x, split, axis=-1)
    selected = np.sort(partitioned[..., split:], axis=-1)

    output = np.empty(output_shape, dtype=np.float32)
    output[...] = selected[..., ::-1]
    return output
