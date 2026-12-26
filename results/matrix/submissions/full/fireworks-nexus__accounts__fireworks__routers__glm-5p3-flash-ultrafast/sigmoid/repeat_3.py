import numpy as np


def kernel(x):
    x = np.asarray(x)

    # Promote to float64 for accurate, overflow-free evaluation of the
    # logistic function, then round the final result to the declared
    # float32 output dtype. This also handles bfloat16 values that are
    # RNE-quantized into float32 containers.
    xd = x.astype(np.float64, copy=True)

    # Numerically stable formulation: let t = -|x| <= 0, so exp(t) can
    # only underflow to 0 and never overflows.
    #   x >= 0:  sigmoid(x) = 1 / (1 + exp(-x)) = 1 / (1 + exp(t))
    #   x <  0:  sigmoid(x) = exp(x) / (1 + exp(x)) = exp(t) / (1 + exp(t))
    t = -np.abs(xd)
    e = np.exp(t)

    out = np.where(xd >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    # np.where allocates a fresh array; the final cast produces a new
    # float32 array of the declared shape. The input is never mutated
    # and no view of it is returned.
    return out.astype(np.float32)
