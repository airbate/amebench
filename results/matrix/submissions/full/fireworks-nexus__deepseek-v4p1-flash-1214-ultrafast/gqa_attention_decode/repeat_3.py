import numpy as np


def kernel(*inputs):
    q, k, v = inputs

    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    num_q_heads = q64.shape[1]
    num_kv_heads = k64.shape[1]
    group_size = num_q_heads // num_kv_heads

    k_rep = np.repeat(k64, group_size, axis=1)
    v_rep = np.repeat(v64, group_size, axis=1)

    scale = 1.0 / np.sqrt(np.float64(q64.shape[-1]))
    scores = np.matmul(q64, np.swapaxes(k_rep, -1, -2)) * scale

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)

    out = np.matmul(weights, v_rep)
    return out.astype(np.float32, copy=True)
