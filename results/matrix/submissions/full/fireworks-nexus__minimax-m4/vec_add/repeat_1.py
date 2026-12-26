import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_add expects exactly two inputs")

    a, b = (np.asarray(value) for value in inputs)
    if a.shape != b.shape:
        raise ValueError("vec_add inputs must have equal shapes")

    out = np.empty(a.shape, dtype=np.float32)
    np.add(a, b, out=out, dtype=np.float32)
    return out
