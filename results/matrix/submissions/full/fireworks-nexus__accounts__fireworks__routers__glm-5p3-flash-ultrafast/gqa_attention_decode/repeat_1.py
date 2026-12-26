import numpy as np


def kernel(*inputs):
    q = np.asarray(inputs[0], dtype=np.float32)
    k = np.asarray(inputs[1], dtype=np.float32)
    v = np.asarray(inputs[2], dtype=np.float32)

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("gqa_attention_decode expects 4-D q/k/v tensors")

    B, Hq, L, D = q.shape
    Bk, Hkv, S, Dk = k.shape
    Bv, Hvk, Sv, Dv = v.shape

    if not (Bk == B and Bv == B and Dk == D and Dv == D and Sv == S):
        raise ValueError("incompatible q/k/v shapes for gqa_attention_decode")

    # Explicit KV-head mapping: contiguous blocks of query heads share one
    # KV head (standard grouped-query attention grouping).
    if Hkv == Hq:
        kv_idx = np.arange(Hq, dtype=np.int64)
    elif Hq % Hkv == 0:
        group = Hq // Hkv
        kv_idx = np.arange(Hq, dtype=np.int64) // group
    else:
        kv_idx = np.arange(Hq, dtype=np.int64) % Hkv

    # Gather per-query-head KV tensors (fancy indexing copies; inputs are
    # never mutated and the output is never a view of an input).
    k_h = k[:, kv_idx, :, :]
    v_h = v[:, kv_idx, :, :]

    # Higher-precision accumulation for scores, softmax, and PV product.
    q64 = q.astype(np.float64)
    k64 = k_h.astype(np.float64)
    v64 = v_h.astype(np.float64)

    scale = 1.0 / np.sqrt(float(D))
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale  # (B, Hq, L, S)

    # Stable softmax over the key positions.
    row_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - row_max)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    out = np.matmul(probs, v64)  # (B, Hq, L, D)
    return out.astype(np.float32)
