"""Agent-written reduce_sum submission."""

import numpy as np


def kernel(x):
    total = np.sum(x, axis=-1, dtype=np.float64)
    return total.astype(np.float32, copy=False)
