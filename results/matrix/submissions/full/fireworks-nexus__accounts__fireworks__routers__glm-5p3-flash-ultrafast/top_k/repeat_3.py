import numpy as np


def kernel(*inputs, **params):
    if not inputs:
        raise ValueError("top_k expects at least one input tensor")
    x = inputs[0]

    # k may arrive as a keyword parameter, a positional scalar, or default to 3.
    k = params.get("k", None)
    if k is None and len(inputs) > 1:
        k = inputs[1]
    if k is None:
        k = 3
    k = int(k)

    a = np.asarray(x)
    if a.dtype != np.float32:
        a = a.astype(np.float32)

    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return np.empty(a.shape[:-1] + (0,), dtype=np.float32)

    n = a.shape[-1]
    if k > n:
        raise ValueError("k must not exceed the size of the last dimension")

    # Select the k largest elements along the last axis (unordered), then
    # sort them into descending order. All operations produce fresh arrays;
    # the input is never mutated or aliased in the result.
    if k < n:
        top = np.partition(a, n - k, axis=-1)[..., n - k:]
    else:
        top = a.copy()

    top.sort(axis=-1)
    out = top[..., ::-1]
    return np.ascontiguousarray(out, dtype=np.float32)
