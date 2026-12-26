import numpy as np


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("flash_attention expects exactly three inputs: q, k, v")

    q_in, k_in, v_in = inputs
    q = np.asarray(q_in, dtype=np.float64)
    k = np.asarray(k_in, dtype=np.float64)
    v = np.asarray(v_in, dtype=np.float64)

    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("q, k, and v must have at least two dimensions")

    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same head dimension")

    if k.shape[-2] != v.shape[-2]:
        raise ValueError("k and v must have the same sequence length")

    if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2]:
        raise ValueError("q, k, and v must have matching leading dimensions")

    lead = q.shape[:-2]
    q_len = q.shape[-2]
    k_len = k.shape[-2]
    head_dim = q.shape[-1]
    value_dim = v.shape[-1]

    if head_dim == 0:
        raise ValueError("head dimension must be nonzero")
    if k_len == 0:
        raise ValueError("key/value sequence length must be nonzero")

    n = 1
    for d in lead:
        n *= d

    q_flat = q.reshape(n, q_len, head_dim)
    k_flat = k.reshape(n, k_len, head_dim)
    v_flat = v.reshape(n, k_len, value_dim)

    out = np.empty((n, q_len, value_dim), dtype=np.float64)
    scale = 1.0 / np.sqrt(float(head_dim))

    for b in range(n):
        qb = q_flat[b]
        kb = k_flat[b]
        vb = v_flat[b]

        running_max = np.full(q_len, -np.inf, dtype=np.float64)
        running_sum = np.zeros(q_len, dtype=np.float64)
        accumulator = np.zeros((q_len, value_dim), dtype=np.float64)

        for j in range(k_len):
            scores = (qb @ kb[j]) * scale
            new_max = np.maximum(running_max, scores)

            alpha = np.exp(running_max - new_max)
            beta = np.exp(scores - new_max)

            running_sum = running_sum * alpha + beta
            accumulator = (
                accumulator * alpha[:, None]
                + beta[:, None] * vb[j][None, :]
            )
            running_max = new_max

        out[b] = accumulator / running_sum[:, None]

    out = out.reshape(lead + (q_len, value_dim))
    return np.asarray(out, dtype=np.float32)
