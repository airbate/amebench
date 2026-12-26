import numpy as np


def kernel(q, k, v):
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)

    if q.ndim < 2:
        raise ValueError("expected at least 2D inputs (seq, head_dim)")

    orig_shape = q.shape
    Sq = int(orig_shape[-2])
    D = int(orig_shape[-1])
    Sk = int(k.shape[-2])
    Sv = int(v.shape[-2])

    B = 1
    for d in orig_shape[:-2]:
        B *= int(d)

    # Higher-precision accumulation (float64) for the online-softmax state.
    qf = np.ascontiguousarray(q, dtype=np.float64).reshape(B, Sq, D)
    kf = np.ascontiguousarray(k, dtype=np.float64).reshape(B, Sk, D)
    vf = np.ascontiguousarray(v, dtype=np.float64).reshape(B, Sv, D)

    out = np.zeros((B, Sq, D), dtype=np.float64)

    scale = 1.0 / np.sqrt(D) if D > 0 else 0.0

    # Tiled (flash-style) pass: never materialize the full Sq x Sk score matrix.
    blk = 128
    Bq = min(blk, Sq) if Sq > 0 else 1
    Bc = min(blk, Sk) if Sk > 0 else 1

    kt = np.ascontiguousarray(kf.transpose(0, 2, 1))  # (B, D, Sk)

    for i0 in range(0, Sq, Bq):
        i1 = min(i0 + Bq, Sq)
        bq = i1 - i0
        qi = qf[:, i0:i1, :]                              # (B, bq, D)

        acc = np.zeros((B, bq, D), dtype=np.float64)      # running numerator
        m = np.full((B, bq), -np.inf, dtype=np.float64)   # running row max
        l = np.zeros((B, bq), dtype=np.float64)           # running row sum

        for j0 in range(0, Sk, Bc):
            j1 = min(j0 + Bc, Sk)

            scores = np.matmul(qi, kt[:, :, j0:j1]) * scale  # (B, bq, bc)

            block_max = scores.max(axis=-1)
            new_max = np.maximum(m, block_max)

            # Numerically stable exponentials (all exponents <= 0).
            p = np.exp(scores - new_max[..., None])

            # Rescale previous state; a -inf running max contributes factor 0.
            alpha = np.where(np.isneginf(m), 0.0, np.exp(m - new_max))

            acc = acc * alpha[..., None] + np.matmul(p, vf[:, j0:j1, :])
            l = l * alpha + p.sum(axis=-1)
            m = new_max

        denom = np.where(l == 0.0, 1.0, l)
        out[:, i0:i1, :] = acc / denom[..., None]

    return out.reshape(orig_shape).astype(np.float32)
