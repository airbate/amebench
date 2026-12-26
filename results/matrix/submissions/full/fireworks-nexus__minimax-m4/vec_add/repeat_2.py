import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_add expects exactly two inputs")
    a, b = inputs
    result = np.add(np.asarray(a), np.asarray(b), dtype=np.float32)
    return np.asarray(result, dtype=np.float32)
