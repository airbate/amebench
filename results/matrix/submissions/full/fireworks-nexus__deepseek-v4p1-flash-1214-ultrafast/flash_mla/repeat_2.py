import numpy as np


def kernel(*inputs):
    q, k, v = inputs

    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    scale = np.sqrt(np.float64(q.shape[-1]))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / scale

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)

    out = np.matmul(weights, v)
    return np.asarray(out, dtype=np.float32)
