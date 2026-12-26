import numpy as np


def kernel(x, weight, bias):
    values = x.astype(np.float64)
    mean = np.mean(values, axis=-1, keepdims=True)
    variance = np.mean(np.square(values - mean), axis=-1, keepdims=True)
    return ((values - mean) / np.sqrt(variance + 1.0e-5) * weight + bias).astype(np.float32)
