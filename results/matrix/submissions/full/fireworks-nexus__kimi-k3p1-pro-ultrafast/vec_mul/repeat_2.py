import numpy as np


def _round_to_bfloat16(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    quantized = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isfinite(values), quantized, values).astype(
        np.float32, copy=False
    )


def kernel(*inputs):
    a, b = inputs
    product = np.multiply(
        np.asarray(a, dtype=np.float32),
        np.asarray(b, dtype=np.float32),
        dtype=np.float32,
    )
    return _round_to_bfloat16(product)
