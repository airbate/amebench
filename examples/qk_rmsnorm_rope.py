import numpy as np


def normalize(values, weight):
    values = values.astype(np.float64)
    variance = np.mean(values * values, axis=-1, keepdims=True)
    return values / np.sqrt(variance + 1.0e-6) * weight.astype(np.float64)


def kernel(q, k, q_weight, k_weight, cos, sin, positions):
    q_values = normalize(q, q_weight)
    k_values = normalize(k, k_weight)
    cos_values = cos.astype(np.float64)[positions][:, :, None, :]
    sin_values = sin.astype(np.float64)[positions][:, :, None, :]

    def rotate(values):
        half = values.shape[-1] // 2
        first, second = values[..., :half], values[..., half:]
        return np.concatenate((first * cos_values - second * sin_values,
                               second * cos_values + first * sin_values), axis=-1)

    return rotate(q_values).astype(np.float32), rotate(k_values).astype(np.float32)
