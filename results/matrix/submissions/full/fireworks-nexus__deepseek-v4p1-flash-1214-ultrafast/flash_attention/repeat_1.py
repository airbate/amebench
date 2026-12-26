import numpy as np


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("flash_attention expects exactly three inputs: q, k, v")

    q = np.asarray(inputs[0])
    k = np.asarray(inputs[1])
    v = np.asarray(inputs[2])

    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("q, k, and v must have at least two dimensions")

    q_len, q_dim = q.shape[-2], q.shape[-1]
    k_len, k_dim = k.shape[-2], k.shape[-1]
    v_len, v_dim = v.shape[-2], v.shape[-1]

    if q_dim != k_dim:
        raise ValueError("q and k must have the same feature dimension")
    if k_len != v_len:
        raise ValueError("k and v must have the same sequence length")
    if k_len == 0:
        raise ValueError("attention sequence length must be positive")

    q_lead = q.shape[:-2]
    k_lead = k.shape[:-2]
    v_lead = v.shape[:-2]
    lead_shape = np.broadcast_shapes(q_lead, k_lead, v_lead)

    out = np.empty(lead_shape + (q_len, v_dim), dtype=np.float32)

    q_b = np.broadcast_to(q, lead_shape + (q_len, q_dim))
    k_b = np.broadcast_to(k, lead_shape + (k_len, k_dim))
    v_b = np.broadcast_to(v, lead_shape + (k_len, v_dim))

    lead_count = int(np.prod(lead_shape)) if lead_shape else 1

    q_flat = q_b.reshape(lead_count, q_len, q_dim)
    k_flat = k_b.reshape(lead_count, k_len, k_dim)
    v_flat = v_b.reshape(lead_count, k_len, v_dim)
    out_flat = out.reshape(lead_count, q_len, v_dim)

    scale = 1.0 / np.sqrt(float(q_dim))

    for b in range(lead_count):
        q_batch = q_flat[b]
        k_batch = k_flat[b]
        v_batch = v_flat[b]

        for i in range(q_len):
            qi = q_batch[i].astype(np.float64, copy=False)

            first_score = float(np.dot(qi, k_batch[0].astype(np.float64, copy=False))) * scale
            running_max = first_score
            running_sum = 1.0
            accumulator = v_batch[0].astype(np.float64, copy=True)

            for j in range(1, k_len):
                score = float(np.dot(qi, k_batch[j].astype(np.float64, copy=False))) * scale

                if score > running_max:
                    alpha = np.exp(running_max - score)
                    running_sum = running_sum * alpha + 1.0
                    accumulator = accumulator * alpha + v_batch[j].astype(np.float64, copy=False)
                    running_max = score
                else:
                    beta = np.exp(score - running_max)
                    running_sum += beta
                    accumulator += beta * v_batch[j].astype(np.float64, copy=False)

            out_flat[b, i] = (accumulator / running_sum).astype(np.float32)

    return out
