import numpy as np


def kernel(*inputs):
    a, b = inputs
    return np.add(a, b, dtype=np.float32)
