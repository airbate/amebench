import numpy as np


def kernel(*inputs):
    """Sigmoid Linear Unit: out = x * sigmoid(x), elementwise.

    Computed in float64 (higher precision than the float32/bf16
    containers) with a numerically stable sigmoid, then cast to the
    declared float32 output dtype.
    """
    x = np.asarray(inputs[0])

    # Higher-precision working copy; never mutates the input.
    xf = x.astype(np.float64, copy=True)

    # Stable sigmoid via z = exp(-|x|) in (0, 1]:
    #   x >= 0:  sigmoid(x) = 1 / (1 + z)
    #   x <  0:  sigmoid(x) = z / (1 + z)
    # Avoids overflow of exp(-x) for large-magnitude negative inputs.
    z = np.exp(-np.abs(xf))
    sig = np.where(xf >= 0, 1.0, z) / (1.0 + z)

    out = xf * sig

    # astype always returns a fresh array; never a view of the input.
    return out.astype(np.float32)
