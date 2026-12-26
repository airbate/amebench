import numpy as np

def kernel(*inputs):
    table, indices = inputs
    table_arr = np.asarray(table, dtype=np.float32)
    idx_arr = np.asarray(indices, dtype=np.int32)
    gathered = np.take(table_arr, idx_arr, axis=0)
    return np.array(gathered, dtype=np.float32, copy=True)
