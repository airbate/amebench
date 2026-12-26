import numpy as np

def kernel(q, k, v):
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)

    d = q.shape[-1]
    scale = np.float32(1.0 / np.sqrt(np.float32(d)))

    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale

    max_scores = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    probs = exp_scores / denom

    out = np.matmul(probs, v)
    return np.array(out, dtype=np.float32, copy=True)
