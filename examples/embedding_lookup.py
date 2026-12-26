import numpy as np


def kernel(table, indices):
    return np.array(table[indices], dtype=np.float32, copy=True)
