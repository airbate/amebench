import numpy as np

def kernel(*inputs):
    a, b = inputs
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    return np.add(a_arr, b_arr, dtype=np.float32)
