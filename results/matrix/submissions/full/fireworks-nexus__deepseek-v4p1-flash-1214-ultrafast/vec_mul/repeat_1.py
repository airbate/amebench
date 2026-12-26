import numpy as np

def _round_to_bf16_in_float32(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded = (u + bias) & np.uint32(0xFFFF0000)
    y = rounded.view(np.float32)
    nan_mask = np.isnan(x)
    if np.any(nan_mask):
        y = np.where(nan_mask, x, y).astype(np.float32, copy=False)
    return y

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("vec_mul expects exactly two inputs")
    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)
    prod = np.multiply(a, b, dtype=np.float32)
    out = _round_to_bf16_in_float32(prod)
    return np.array(out, dtype=np.float32, copy=True)
