import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_add expects exactly two inputs: a, b")

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # General path: let NumPy broadcasting handle any valid shape pair.
    # Accumulate in float64 (higher precision than required float32) so that
    # bfloat16-quantized values stored in float32 containers are summed
    # without any precision loss, then round once to the declared dtype.
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    out64 = np.add(a64, b64)

    out = np.empty(out64.shape, dtype=np.float32)
    np.copyto(out, out64, casting="unsafe")

    return out
