import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_add expects exactly two inputs")

    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)

    if a.shape != b.shape:
        raise ValueError("vec_add inputs must have equal shapes")

    out = np.empty(a.shape, dtype=np.float32)
    np.add(a, b, out=out, casting="same_kind")
    return out
