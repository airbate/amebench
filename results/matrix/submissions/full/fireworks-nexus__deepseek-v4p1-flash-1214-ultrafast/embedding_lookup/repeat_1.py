import numpy as np

def kernel(*inputs):
    table, indices = inputs
    table = np.asarray(table)
    indices = np.asarray(indices, dtype=np.int32)
    out = np.take(table, indices, axis=0)
    return np.array(out, dtype=np.float32, copy=True, order="C")
