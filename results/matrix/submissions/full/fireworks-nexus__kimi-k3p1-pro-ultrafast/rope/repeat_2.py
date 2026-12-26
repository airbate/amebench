import numpy as np


def kernel(*inputs):
    x, cos, sin = (np.asarray(value, dtype=np.float32) for value in inputs)

    if x.ndim < 2 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have an even final feature dimension")

    half = x.shape[-1] // 2
    if cos.shape != sin.shape or cos.ndim != 2 or cos.shape != (x.shape[1] if x.ndim > 2 else x.shape[0], half):
        raise ValueError("cos and sin must have shape (sequence_length, feature_dim / 2)")

    table_shape = [1] * x.ndim
    table_shape[1 if x.ndim > 2 else 0] = cos.shape[0]
    table_shape[-1] = half
    cos = cos.reshape(table_shape)
    sin = sin.reshape(table_shape)

    first = x[..., :half]
    second = x[..., half:]

    out = np.empty(x.shape, dtype=np.float32)
    out[..., :half] = first * cos - second * sin
    out[..., half:] = second * cos + first * sin
    return out
