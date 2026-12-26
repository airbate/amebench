import numpy as np

def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("flash_mla expects exactly three inputs: q, k, v")
    q, k, v = inputs

    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)

    q64 = q.astype(np.float64, copy=False)
    k64 = k.astype(np.float64, copy=False)
    v64 = v.astype(np.float64, copy=False)

    d = q64.shape[-1]
    scale = 1.0 / np.sqrt(np.float64(d))

    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale

    max_scores = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    probs = exp_scores / denom

    out = np.matmul(probs, v64)
    return np.asarray(out, dtype=np.float32).copy()
