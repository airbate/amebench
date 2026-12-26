import numpy as np

def kernel(*inputs):
    table, indices = inputs
    gathered = np.take(table, indices, axis=0)
    return np.array(gathered, dtype=np.float32, copy=True)
