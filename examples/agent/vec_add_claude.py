"""Agent-written vec_add submission."""

import numpy as np


def kernel(a, b):
    return np.add(a, b, dtype=np.float32)
