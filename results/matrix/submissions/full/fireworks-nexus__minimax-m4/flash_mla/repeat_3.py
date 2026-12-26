import numpy as np


def kernel(*inputs):
    q, k, v = inputs

    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)

    scale = 1.0 / np.sqrt(np.float64(q64.shape[-1]))
    logits = np.matmul(q64, np.swapaxes(k64, -1, -2))
    logits *= scale

    row_max = np.max(logits, axis=-1, keepdims=True)
    logits -= row_max
    np.exp(logits, out=logits)
    logits /= np.sum(logits, axis=-1, keepdims=True)

    out = np.matmul(logits, v64)
    return np.array(out, dtype=np.float32, copy=True)
