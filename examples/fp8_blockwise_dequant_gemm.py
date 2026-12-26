import numpy as np


def decode(values):
    bits = values.astype(np.uint8)
    sign = np.where((bits & 0x80) != 0, -1.0, 1.0)
    exponent = ((bits >> 3) & 0x0F).astype(np.int32)
    mantissa = (bits & 0x07).astype(np.float64)
    magnitude = np.where(exponent == 0, mantissa * 2.0**-9,
                         (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0))
    return sign * magnitude


def kernel(a, b, a_scales, b_scales):
    m, k = a.shape
    n = b.shape[1]
    a_index = np.arange(m)[:, None] // 128, np.arange(k)[None, :] // 128
    b_index = np.arange(k)[:, None] // 128, np.arange(n)[None, :] // 128
    a_values = decode(a) * a_scales.astype(np.float64)[a_index]
    b_values = decode(b) * b_scales.astype(np.float64)[b_index]
    return (a_values @ b_values).astype(np.float32)
