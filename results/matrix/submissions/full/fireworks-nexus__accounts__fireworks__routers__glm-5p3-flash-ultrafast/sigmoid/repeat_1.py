import numpy as np


def kernel(x):
    x_arr = np.asarray(x)

    # Evaluate in float64 for accuracy (also covers bfloat16 values stored in
    # float32 containers); the declared output dtype is float32.
    xf = x_arr.astype(np.float64, copy=True)

    out = np.empty(xf.shape, dtype=np.float32)

    pos = xf >= 0.0
    neg = ~pos

    # For x >= 0: sigmoid(x) = 1 / (1 + exp(-x)).
    # The exp argument is <= 0, so it cannot overflow.
    xp = xf[pos]
    if xp.size:
        out[pos] = 1.0 / (1.0 + np.exp(-xp))

    # For x < 0: sigmoid(x) = exp(x) / (1 + exp(x)).
    # The exp argument is < 0, so it cannot overflow; this avoids the
    # overflow that exp(-x) would suffer for large negative x.
    xn = xf[neg]
    if xn.size:
        ex = np.exp(xn)
        out[neg] = ex / (1.0 + ex)

    return out
