import numpy as np


def kernel(q, k_cache, v_cache, sequence_lengths):
    result = np.empty((q.shape[0], q.shape[1], 1, v_cache.shape[-1]), dtype=np.float64)
    for batch in range(q.shape[0]):
        length = int(sequence_lengths[batch])
        for head in range(q.shape[1]):
            keys = k_cache[batch, :length, head].astype(np.float64)
            values = v_cache[batch, :length, head].astype(np.float64)
            scores = q[batch, head].astype(np.float64) @ keys.T / np.sqrt(q.shape[-1])
            scores -= np.max(scores)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities)
            result[batch, head, 0] = probabilities @ values
    return result.astype(np.float32)
