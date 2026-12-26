import numpy as np


def kernel(x):
    """Stable softmax over the last dimension.

    Subtracts the per-row maximum before exponentiating to avoid overflow,
    accumulates in float64 (higher precision than the required float32), and
    returns a freshly allocated float32 array of the same shape as the input.
    Works for any input shape with at least one element; the reduction is
    always over the final axis.
    """
    x = np.asarray(x)
    out_dtype = np.dtype(np.float32)

    # Degenerate case: no elements to reduce over; return an empty array
    # with the declared dtype and matching shape.
    if x.size == 0:
        return np.empty(x.shape, dtype=out_dtype)

    # Copy into float64 so bfloat16-quantized values (stored in float32
    # containers) and the exp/sum/divide chain are computed with ample
    # headroom relative to the rtol=1e-5 / atol=1e-6 tolerances.
    xf = x.astype(np.float64, copy=True)

    # Max-subtraction for numerical stability along the last axis.
    row_max = np.max(xf, axis=-1, keepdims=True)
    e = np.exp(xf - row_max)

    denom = np.sum(e, axis=-1, keepdims=True)
    probs = e / denom

    # Fresh float32 output; never a view or alias of the input.
    return probs.astype(out_dtype, copy=True)
