import math
import numpy as np


def kernel(q, k, v):
    """
    Stable scaled dot-product attention computed with a blocked online-softmax
    (flash-attention style) pass: query blocks stream over key/value blocks,
    keeping running max (m), running normalizer (l), and running output
    accumulator (acc), so no global score matrix is ever materialized.

    q: (..., Sq, D), k: (..., Sk, D), v: (..., Sk, Dv)  ->  (..., Sq, Dv)
    Accumulation is done in float64; output is float32.
    """
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)

    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("expected inputs with shape (..., seq, dim)")

    Sq, D = q.shape[-2], q.shape[-1]
    Sk = k.shape[-2]
    Dv = v.shape[-1]

    if k.shape[-1] != D:
        raise ValueError("q and k feature dimensions must match")
    if v.shape[-2] != Sk:
        raise ValueError("k and v sequence dimensions must match")

    lead = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])

    # Softmax over an empty key set is undefined; return zeros for this degenerate case.
    if Sk == 0:
        return np.zeros(lead + (Sq, Dv), dtype=np.float32)

    qf = np.broadcast_to(q, lead + (Sq, D)).astype(np.float64).reshape(-1, Sq, D)
    kf = np.broadcast_to(k, lead + (Sk, D)).astype(np.float64).reshape(-1, Sk, D)
    vf = np.broadcast_to(v, lead + (Sk, Dv)).astype(np.float64).reshape(-1, Sk, Dv)

    B = qf.shape[0]
    out = np.empty((B, Sq, Dv), dtype=np.float64)

    scale = 1.0 / math.sqrt(D) if D > 0 else 0.0

    BQ = max(1, min(32, Sq))
    BK = max(1, min(64, Sk))

    for b in range(B):
        for i0 in range(0, Sq, BQ):
            i1 = min(i0 + BQ, Sq)
            qb = qf[b, i0:i1, :]

            m = np.full((i1 - i0, 1), -np.inf, dtype=np.float64)
            l = np.zeros((i1 - i0, 1), dtype=np.float64)
            acc = np.zeros((i1 - i0, Dv), dtype=np.float64)

            for j0 in range(0, Sk, BK):
                j1 = min(j0 + BK, Sk)

                scores = (qb @ kf[b, j0:j1, :].T) * scale

                m_new = np.maximum(m, scores.max(axis=-1, keepdims=True))

                # alpha = exp(m_old - m_new); 0 when m_old is -inf (first block)
                diff = m - m_new
                alpha = np.exp(diff, where=np.isfinite(diff), out=np.zeros_like(diff))

                p = np.exp(scores - m_new)

                l = l * alpha + p.sum(axis=-1, keepdims=True)
                acc = acc * alpha + p @ vf[b, j0:j1, :]
                m = m_new

            out[b, i0:i1, :] = acc / l

    return out.reshape(lead + (Sq, Dv)).astype(np.float32)
