import numpy as np


def _round_to_bf16_float32(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)

    exp_mask = np.uint32(0x7F800000)
    mant_mask = np.uint32(0x007FFFFF)
    top_mask = np.uint32(0xFFFF0000)

    is_special = (bits & exp_mask) == exp_mask
    is_nan = is_special & ((bits & mant_mask) != 0)

    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + bias) & top_mask

    special = bits & top_mask
    nan_bits = (bits | np.uint32(0x00400000)) & top_mask

    out_bits = np.where(is_special, special, rounded)
    out_bits = np.where(is_nan, nan_bits, out_bits).astype(np.uint32, copy=False)
    return out_bits.view(np.float32)


def kernel(*inputs):
    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)
    product = np.multiply(a, b, dtype=np.float32)
    return _round_to_bf16_float32(product)
