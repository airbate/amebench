import numpy as np


def kernel(x):
    return np.sum(x.astype(np.float64), axis=-1).astype(np.float32)
