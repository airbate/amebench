import numpy as np


def kernel(q, k, v):
    result = np.empty_like(q, dtype=np.float64)
    heads_per_group = q.shape[1] // k.shape[1]
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            kv_head = head // heads_per_group
            for position in range(q.shape[2]):
                running_max = -np.inf
                running_sum = 0.0
                accumulator = np.zeros(v.shape[-1], dtype=np.float64)
                for key_position in range(position + 1):
                    score = np.dot(q[batch, head, position].astype(np.float64),
                                   k[batch, kv_head, key_position].astype(np.float64)) / np.sqrt(q.shape[-1])
                    new_max = max(running_max, score)
                    correction = np.exp(running_max - new_max) if np.isfinite(running_max) else 0.0
                    weight = np.exp(score - new_max)
                    running_sum = running_sum * correction + weight
                    accumulator = accumulator * correction + weight * v[batch, kv_head, key_position]
                    running_max = new_max
                result[batch, head, position] = accumulator / running_sum
    return result.astype(np.float32)
