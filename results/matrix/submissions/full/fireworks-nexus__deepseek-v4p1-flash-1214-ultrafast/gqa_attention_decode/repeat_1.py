import numpy as np


def kernel(q, k, v):
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    if q_arr.ndim != 4 or k_arr.ndim != 4 or v_arr.ndim != 4:
        raise ValueError("q, k, and v must be 4D arrays")

    batch, num_q_heads, q_len, head_dim = q_arr.shape
    k_batch, num_kv_heads, kv_len, k_head_dim = k_arr.shape
    v_batch, v_kv_heads, v_len, v_head_dim = v_arr.shape

    if k_head_dim != head_dim or v_head_dim != head_dim:
        raise ValueError("head dimensions must match")
    if num_kv_heads != v_kv_heads or kv_len != v_len:
        raise ValueError("k and v shapes must match")
    if k_batch not in (1, batch) or v_batch not in (1, batch):
        raise ValueError("k and v batch dimensions must be 1 or match q")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")

    out = np.empty((batch, num_q_heads, q_len, head_dim), dtype=np.float32)

    if kv_len == 0:
        out.fill(0.0)
        return out

    group_size = num_q_heads // num_kv_heads
    scale = 1.0 / np.sqrt(np.float64(head_dim))

    for b in range(batch):
        kb = b if k_batch == batch else 0
        vb = b if v_batch == batch else 0

        for h in range(num_q_heads):
            kvh = h // group_size

            qh = q_arr[b, h]          # (q_len, head_dim)
            kh = k_arr[kb, kvh]       # (kv_len, head_dim)
            vh = v_arr[vb, kvh]       # (kv_len, head_dim)

            scores = (qh @ kh.T) * scale  # (q_len, kv_len)

            row_max = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - row_max)
            denom = np.sum(exp_scores, axis=1, keepdims=True)
            probs = exp_scores / denom

            out[b, h] = (probs @ vh).astype(np.float32)

    return out
