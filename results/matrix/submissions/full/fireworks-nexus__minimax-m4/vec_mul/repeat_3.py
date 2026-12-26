import numpy as np


def _round_bfloat16(values):
    values = np.ascontiguousarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    bits = values.view(np.uint32)
    bits = np.where(finite, bits, np.uint32(0))
    bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = (bits + bias) & np.uint32(0xFFFF0000)
    rounded = np.asarray(rounded, dtype=np.uint32)
    result = rounded.view(np.float32)
    return np.asarray(np.where(finite, result, values), dtype=np.float32)


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_mul expects exactly two inputs")

    a, b = inputs
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        product = np.multiply(
            np.asarray(a, dtype=np.float64),
            np.asarray(b, dtype=np.float64),
            dtype=np.float64,
        )
        return _round_bfloat16(product)
