import numpy as np


def kernel(x, weight):
    values = x.astype(np.float64)
    variance = np.mean(values * values, axis=-1, keepdims=True)
    normalized = (values / np.sqrt(variance + 1.0e-6) * weight.astype(np.float64)).astype(np.float32)
    max_abs = np.max(np.abs(normalized), axis=-1)
    scales = (max_abs / np.float32(127.0)).astype(np.float32)
    scales = np.where(max_abs == 0.0, np.float32(1.0), scales).astype(np.float32)
    quantized = np.clip(np.rint(normalized / scales[:, None]), -128.0, 127.0).astype(np.int8)
    return normalized, quantized, scales
