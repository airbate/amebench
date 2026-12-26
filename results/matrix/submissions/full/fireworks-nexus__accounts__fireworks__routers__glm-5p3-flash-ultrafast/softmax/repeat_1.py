import numpy as np


def kernel(x, axis=-1):
    """Stable softmax over the given axis (default: last dimension).

    Computes in float64 for high-precision accumulation, then casts the
    result to the declared output dtype (float32). The input is never
    mutated and the returned array is always freshly allocated.
    """
    x = np.asarray(x)

    out_dtype = np.dtype(np.float32)

    # A scalar's last axis holds a single element; softmax of one element is 1.
    if x.ndim == 0:
        return np.ones((), dtype=out_dtype)

    # Normalize negative axis (e.g. -1 -> last dimension).
    if axis < 0:
        axis += x.ndim

    # Zero-sized input (including a zero-length reduction axis): an
    # empty output of the declared dtype is the only sensible result.
    if x.size == 0:
        return np.empty(x.shape, dtype=out_dtype)

    # Higher-precision working copy; also guarantees the input is untouched.
    xf = x.astype(np.float64, copy=True)

    # Shift by the per-slice max so exp() never overflows for large inputs.
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)

    # Sum in float64 (NumPy uses pairwise summation), then normalize.
    s = np.sum(e, axis=axis, keepdims=True)
    y = e / s

    return y.astype(out_dtype)
