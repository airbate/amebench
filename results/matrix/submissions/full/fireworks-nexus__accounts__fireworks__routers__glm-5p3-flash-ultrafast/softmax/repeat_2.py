import numpy as np


def kernel(*inputs, axis=-1):
    x = np.asarray(inputs[0])
    out_dtype = np.dtype(np.float32)

    # Degenerate case: a 0-d array's last axis holds a single element,
    # and softmax over a single element is exactly 1.
    if x.ndim == 0:
        return np.ones((), dtype=out_dtype)

    # Fresh float64 copy: never mutates or aliases the input, and gives
    # higher-than-float32 precision for the exp/sum/divide pipeline.
    xf = np.array(x, dtype=np.float64, copy=True)

    # Numerically stable softmax: shift by the max along the target axis
    # before exponentiating so exp() cannot overflow.
    row_max = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - row_max)
    s = np.sum(e, axis=axis, keepdims=True)
    y = e / s

    # y is a newly allocated array; cast to the declared output dtype.
    return y.astype(out_dtype, copy=False)
