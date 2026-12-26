"""Agent-written sigmoid submission using sign-split exponentials."""

import numpy as np


def kernel(x):
    values = np.asarray(x, dtype=np.float64)
    result = np.empty_like(values)
    nonnegative = values >= 0.0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exponentials = np.exp(values[~nonnegative])
    result[~nonnegative] = exponentials / (1.0 + exponentials)
    return result.astype(np.float32)
