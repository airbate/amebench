import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("mla_kv_compression expects exactly two inputs")

    a, b = inputs
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError("mla_kv_compression expects 2D inputs")
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError("inner dimensions must match")

    # Inputs are BF16-quantized values stored in float32 containers.
    # Accumulate in float64 for accuracy, then return the declared float32 output.
    a64 = a_arr.astype(np.float64, copy=False)
    b64 = b_arr.astype(np.float64, copy=False)
    result = np.matmul(a64, b64)

    return np.asarray(result, dtype=np.float32)
