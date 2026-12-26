import numpy as np


def kernel(*inputs):
    a, b = inputs
    a_f32 = np.asarray(a, dtype=np.float32)
    b_f32 = np.asarray(b, dtype=np.float32)
    result = np.matmul(a_f32, b_f32)
    return np.array(result, dtype=np.float32, copy=True)
