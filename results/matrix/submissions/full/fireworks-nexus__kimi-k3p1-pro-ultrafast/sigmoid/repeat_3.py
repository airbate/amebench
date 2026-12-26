import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    out = np.empty(x.shape, dtype=np.float32)

    nonnegative = x >= 0
    negative = ~nonnegative

    exp_term = np.exp(-x[nonnegative])
    out[nonnegative] = 1.0 / (1.0 + exp_term)

    exp_term = np.exp(x[negative])
    out[negative] = exp_term / (1.0 + exp_term)

    return out
