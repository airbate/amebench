import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0])

    # Promote to float64 for the computation so float32 (and
    # bfloat16-quantized values stored in float32 containers) are
    # processed with high precision before the final cast.
    xf = x.astype(np.float64, copy=True)

    # Numerically stable SiLU:
    #   x * sigmoid(x) = 0.5 * x * (1 + tanh(x / 2))
    # tanh saturates gracefully, so there is no exp overflow for
    # large-magnitude inputs and no branching/warnings required.
    out = 0.5 * xf * (1.0 + np.tanh(0.5 * xf))

    # Return a fresh array (never a view of the input) with the
    # declared output dtype.
    return out.astype(np.float32)
