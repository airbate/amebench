import numpy as np


def kernel(*inputs):
    table, indices = inputs
    table = np.asarray(table)
    indices = np.asarray(indices)
    gathered = np.take(table, indices.astype(np.intp, copy=False), axis=0)
    return np.array(gathered, dtype=table.dtype, copy=True)
