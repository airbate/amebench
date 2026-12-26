import numpy as np


def kernel(a, b):
    return (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)
