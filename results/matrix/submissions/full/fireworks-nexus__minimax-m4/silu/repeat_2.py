import numpy as np


def kernel(*inputs):
    if len(inputs) != 1:
        raise ValueError("silu expects exactly one input")

    x = np.asarray(inputs[0], dtype=np.float64)
    nonnegative = x >= 0

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        exp_value = np.exp(np.where(nonnegative, -x, x))
        denominator = 1.0 + exp_value
        result = np.where(
            nonnegative,
            x / denominator,
            x * exp_value / denominator,
        )

    return np.asarray(result, dtype=np.float32)
