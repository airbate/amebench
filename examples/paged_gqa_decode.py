import numpy as np


def kernel(q, k_cache, v_cache, block_table, sequence_lengths):
    result = np.empty((q.shape[0], q.shape[1], 1, v_cache.shape[-1]), dtype=np.float64)
    heads_per_group = q.shape[1] // k_cache.shape[1]
    block_size = k_cache.shape[2]
    for batch in range(q.shape[0]):
        logical = np.arange(int(sequence_lengths[batch]))
        blocks = block_table[batch, logical // block_size]
        slots = logical % block_size
        for head in range(q.shape[1]):
            kv_head = head // heads_per_group
            keys = k_cache[blocks, kv_head, slots].astype(np.float64)
            values = v_cache[blocks, kv_head, slots].astype(np.float64)
            scores = q[batch, head].astype(np.float64) @ keys.T / np.sqrt(q.shape[-1])
            scores -= np.max(scores)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities)
            result[batch, head, 0] = probabilities @ values
    return result.astype(np.float32)
