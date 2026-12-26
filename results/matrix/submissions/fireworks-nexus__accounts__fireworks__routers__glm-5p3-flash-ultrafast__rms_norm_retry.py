import numpy as np

# Normalization epsilon from the task parameters.
_EPS = 1.0e-6


def kernel(*inputs):
    """
    Root-mean-square normalization over the last dimension.

    out = x / sqrt(mean(x^2, axis=-1, keepdims=True) + eps) * weight

    Inputs (NumPy arrays, YAML order):
        x      : floating array, shape (..., N)
        weight : floating array, shape (N,)

    Returns:
        A new array with the same shape as x, normalized over the last
        dimension and scaled by the per-channel weight.
    """
    x = np.asarray(inputs[0])
    weight = None
    if len(inputs) > 1 and inputs[1] is not None:
        weight = np.asarray(inputs[1])

    # Output dtype: keep the input's floating dtype (float32 containers,
    # including RNE-quantized bfloat16 values); promote non-float to float32.
    out_dtype = x.dtype
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.dtype(np.float32)

    # Accumulate and compute in float64 (higher precision than required
    # float32 accumulation) for a stable, deterministic result.
    xf = x.astype(np.float64, copy=True)

    if xf.ndim == 0:
        # Degenerate scalar input: the "last dimension" is the element itself.
        ms = xf * xf
        inv_rms = 1.0 / np.sqrt(ms + _EPS)
        out = xf * inv_rms
    else:
        # Mean of squares over the last dimension, kept for broadcasting.
        ms = np.mean(xf * xf, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + _EPS)
        out = xf * inv_rms

    if weight is not None:
        wf = weight.astype(np.float64, copy=True)
        out = out * wf

    # Cast back to the declared output dtype; always a fresh array,
    # never a view of any input.
    out = np.asarray(out, dtype=out_dtype)
    return out
