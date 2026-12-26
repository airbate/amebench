import numpy as np


def kernel(q, k, v):
    result = np.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=np.float64)
    heads_per_group = q.shape[1] // k.shape[1]
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            kv_head = head // heads_per_group
            scores = q[batch, head].astype(np.float64) @ k[batch, kv_head].astype(np.float64).T
            scores /= np.sqrt(float(q.shape[-1]))
            scores -= np.max(scores, axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
            result[batch, head] = probabilities @ v[batch, kv_head].astype(np.float64)
    return result.astype(np.float32)
