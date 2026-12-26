import math
import numpy as np


def kernel(*inputs):
    q, k, v = inputs

    # Float64 accumulation keeps both the dot products and the online softmax
    # accurate while scores are materialized only one small tile at a time.
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    batch_shape = q.shape[:-2]
    seq_q = q.shape[-2]
    seq_k = k.shape[-2]
    out = np.empty(q.shape[:-1] + (v.shape[-1],), dtype=np.float32)

    if seq_k == 0:
        out.fill(0.0)
        return out

    scale = 1.0 / math.sqrt(q.shape[-1])
    query_tile = 32
    key_tile = 64

    for batch in np.ndindex(batch_shape):
        q_batch = q[batch]
        k_batch = k[batch]
        v_batch = v[batch]
        out_batch = out[batch]

        for qs in range(0, seq_q, query_tile):
            qe = min(qs + query_tile, seq_q)
            q_block = q_batch[qs:qe]
            rows = qe - qs

            running_max = np.full(rows, -np.inf, dtype=np.float64)
            running_sum = np.zeros(rows, dtype=np.float64)
            accumulator = np.zeros((rows, v.shape[-1]), dtype=np.float64)

            for ks in range(0, seq_k, key_tile):
                ke = min(ks + key_tile, seq_k)
                scores = (q_block @ k_batch[ks:ke].T) * scale

                block_max = np.max(scores, axis=1)
                new_max = np.maximum(running_max, block_max)

                # On the first finite block this rescaling factor is zero.
                rescale = np.exp(running_max - new_max)
                probabilities = np.exp(scores - new_max[:, None])

                accumulator *= rescale[:, None]
                accumulator += probabilities @ v_batch[ks:ke]
                running_sum = (
                    running_sum * rescale
                    + np.sum(probabilities, axis=1)
                )
                running_max = new_max

            result = np.zeros_like(accumulator)
            np.divide(
                accumulator,
                running_sum[:, None],
                out=result,
                where=running_sum[:, None] > 0.0,
            )
            out_batch[qs:qe] = result

    return out
