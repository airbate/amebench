import numpy as np

_TOP_K = 3
_SMALL_LAST_DIM = 32


def kernel(*inputs):
    """Largest k values in descending order over the last dimension."""
    if len(inputs) != 1:
        raise ValueError("top_k expects exactly one input array")

    x = np.asarray(inputs[0])
    if x.ndim < 1:
        raise ValueError("top_k requires an input with at least one dimension")

    k = _TOP_K
    n = x.shape[-1]
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= x.shape[-1]")

    if k == 0:
        return np.empty(x.shape[:-1] + (0,), dtype=np.float32)

    if n <= _SMALL_LAST_DIM:
        ordered = np.sort(x, axis=-1)
        out = ordered[..., n - k:][..., ::-1]
    else:
        part = np.partition(x, n - k, axis=-1)
        out = np.sort(part[..., n - k:], axis=-1)[..., ::-1]

    return np.ascontiguousarray(out, dtype=np.float32)
