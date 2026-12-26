import numpy as np


def kernel(q, k, v):
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    if q64.ndim != 4 or k64.ndim != 4 or v64.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 arrays")
    if k64.shape != v64.shape:
        raise ValueError("k and v must have identical shapes")

    batch, q_heads, q_len, head_dim = q64.shape
    kv_batch, kv_heads, kv_len, kv_dim = k64.shape

    if batch != kv_batch:
        raise ValueError("q and k/v batch dimensions must match")
    if head_dim <= 0 or head_dim != kv_dim:
        raise ValueError("q, k, and v must share a positive head dimension")
    if kv_heads <= 0 or q_heads < kv_heads or q_heads % kv_heads != 0:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if kv_len <= 0:
        raise ValueError("KV sequence length must be positive")

    group_size = q_heads // kv_heads

    # Merge each contiguous query-head group with the query-length axis so
    # every KV head is applied to its corresponding group of query heads.
    q_grouped = q64.reshape(
        batch, kv_heads, group_size * q_len, head_dim
    )
    scores = np.matmul(q_grouped, np.swapaxes(k64, -1, -2))
    scores *= 1.0 / np.sqrt(np.float64(head_dim))

    scores -= np.max(scores, axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= np.sum(scores, axis=-1, keepdims=True)

    out = np.matmul(scores, v64)
    out = out.reshape(batch, q_heads, q_len, head_dim)
    return out.astype(np.float32)
