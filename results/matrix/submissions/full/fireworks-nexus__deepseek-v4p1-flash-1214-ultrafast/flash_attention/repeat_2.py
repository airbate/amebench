import numpy as np


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("flash_attention expects exactly three inputs: q, k, v")

    q, k, v = inputs

    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    if q64.ndim < 2 or k64.ndim < 2 or v64.ndim < 2:
        raise ValueError("q, k, and v must have at least two dimensions")

    if q64.shape[:-2] != k64.shape[:-2] or q64.shape[:-2] != v64.shape[:-2]:
        raise ValueError("q, k, and v must have matching leading dimensions")

    if q64.shape[-1] != k64.shape[-1]:
        raise ValueError("q and k must have the same feature dimension")

    if k64.shape[-2] != v64.shape[-2]:
        raise ValueError("k and v must have the same sequence length")

    q_len = q64.shape[-2]
    k_len = k64.shape[-2]
    q_dim = q64.shape[-1]
    v_dim = v64.shape[-1]
    leading = q64.shape[:-2]

    scale = 1.0 / np.sqrt(float(q_dim))

    running_max = np.full(leading + (q_len,), -np.inf, dtype=np.float64)
    running_sum = np.zeros(leading + (q_len,), dtype=np.float64)
    accumulator = np.zeros(leading + (q_len, v_dim), dtype=np.float64)

    for j in range(k_len):
        k_j = k64[..., j, :]
        v_j = v64[..., j, :]

        scores = np.sum(q64 * k_j[..., None, :], axis=-1) * scale

        new_max = np.maximum(running_max, scores)
        alpha = np.exp(running_max - new_max)
        weights = np.exp(scores - new_max)

        running_sum = running_sum * alpha + weights
        accumulator = (
            accumulator * alpha[..., None]
            + weights[..., None] * v_j[..., None, :]
        )
        running_max = new_max

    output = np.zeros_like(accumulator, dtype=np.float64)
    denominator = running_sum[..., None]
    np.divide(accumulator, denominator, out=output, where=denominator != 0.0)

    return output.astype(np.float32, copy=True)
