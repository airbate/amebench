import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("sigmoid expects exactly one input")

    x = np.asarray(inputs[0], dtype=np.float64)

    with np.errstate(under="ignore"):
        z = np.exp(-np.abs(x))

    denominator = 1.0 + z
    result = np.where(x >= 0.0, 1.0 / denominator, z / denominator)
    return result.astype(np.float32, copy=True)
