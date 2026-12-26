import math
import numpy as np


def kernel(q, k, v):
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 arrays")

    batch, num_q_heads, query_len, head_dim = q.shape
    kv_batch, num_kv_heads, seq_len, k_dim = k.shape

    if kv_batch != batch or k_dim != head_dim:
        raise ValueError("incompatible q and k shapes")
    if v.shape[:3] != (batch, num_kv_heads, seq_len):
        raise ValueError("incompatible k and v shapes")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("query heads must be divisible by KV heads")

    qf = q.astype(np.float64, copy=False)
    kf = k.astype(np.float64, copy=False)
    vf = v.astype(np.float64, copy=False)

    out = np.empty(
        (batch, num_q_heads, query_len, v.shape[-1]), dtype=np.float32
    )
    group_size = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    for b in range(batch):
        for h in range(num_q_heads):
            kv_h = h // group_size
            scores = np.matmul(qf[b, h], kf[b, kv_h].T) * scale
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= np.sum(weights, axis=-1, keepdims=True)
            out[b, h] = np.matmul(weights, vf[b, kv_h])

    return out
