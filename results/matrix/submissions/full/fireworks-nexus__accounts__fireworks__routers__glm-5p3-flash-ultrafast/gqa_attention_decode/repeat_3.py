import numpy as np


def kernel(q, k, v):
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("gqa_attention_decode expects 4D q, k, v tensors")

    B, Hq, Tq, Dq = q.shape
    Bk, Hkv, Skv, Dk = k.shape
    Bv, Hkv_v, Skv_v, Dv = v.shape

    if Bk != B or Bv != B:
        raise ValueError("batch dimensions of q, k, v must match")
    if Hkv_v != Hkv:
        raise ValueError("k and v must share the same number of KV heads")
    if Dk != Dq:
        raise ValueError("k head dimension must match q head dimension")
    if Skv_v != Skv:
        raise ValueError("k and v must share the same KV sequence length")
    if Hkv == 0 or Hq % Hkv != 0:
        raise ValueError("number of query heads must be a positive multiple of KV heads")

    group = Hq // Hkv

    # Accumulate in float64 (>= float32 precision as required), cast back at the end.
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)

    # Explicit KV-head mapping (repeat_interleave semantics):
    # KV head j serves query heads [j*group, (j+1)*group).
    k_exp = np.repeat(kf, group, axis=1)  # (B, Hq, Skv, Dk)
    v_exp = np.repeat(vf, group, axis=1)  # (B, Hq, Skv, Dv)

    # Scaled dot-product scores: (B, Hq, Tq, Skv)
    scale = 1.0 / np.sqrt(Dk)
    scores = np.matmul(qf, np.swapaxes(k_exp, -1, -2)) * scale

    # Numerically stable softmax over the KV sequence axis.
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # Weighted sum of values: (B, Hq, Tq, Dv)
    out = np.matmul(probs, v_exp)

    return out.astype(np.float32)
