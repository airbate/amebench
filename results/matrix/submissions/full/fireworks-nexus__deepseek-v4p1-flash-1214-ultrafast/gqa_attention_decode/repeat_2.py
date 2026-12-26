import numpy as np


def kernel(*inputs):
    q, k, v = inputs
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    batch, num_q_heads, q_len, head_dim = q_arr.shape
    num_kv_heads = k_arr.shape[1]
    kv_len = k_arr.shape[2]

    group_size = num_q_heads // num_kv_heads
    scale = 1.0 / np.sqrt(float(head_dim))

    out = np.empty((batch, num_q_heads, q_len, head_dim), dtype=np.float32)

    for b in range(batch):
        for h in range(num_q_heads):
            kv_h = h // group_size
            k_head = k_arr[b, kv_h]
            v_head = v_arr[b, kv_h]

            for qi in range(q_len):
                query = q_arr[b, h, qi]
                scores = np.dot(k_head, query) * scale

                max_score = np.max(scores)
                exp_scores = np.exp(scores - max_score)
                denom = np.sum(exp_scores)
                weights = exp_scores / denom

                result = np.dot(weights, v_head)
                out[b, h, qi] = result.astype(np.float32)

    return out
