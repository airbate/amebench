import numpy as np


def kernel(*inputs):
    table, indices = inputs
    table = np.asarray(table)
    indices = np.asarray(indices)
    gathered = np.take(table, indices, axis=0, mode="raise")
    return np.array(gathered, copy=True)
