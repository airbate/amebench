import math
import numpy as np


def _flash_attention(q, k, v, scale, q_block, k_block):
    """Streaming (online) softmax attention over the key axis.

    q: (L, Sq, D), k: (L, Sk, D), v: (L, Sk, Dv)
    Returns (L, Sq, Dv) float32.  Only a (query tile x key tile) score
    block is ever materialized, never the full score matrix.
    """
    n_lead, sq, _ = q.shape
    sk = k.shape[1]
    dv = v.shape[2]

    out = np.empty((n_lead, sq, dv), dtype=np.float32)
    if n_lead == 0 or sq == 0:
        return out
    if sk == 0:
        out.fill(np.float32(0.0))
        return out

    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        for q0 in range(0, sq, q_block):
            q1 = q0 + q_block
            if q1 > sq:
                q1 = sq
            qb = q[:, q0:q1, :]
            nq = q1 - q0

            m = np.full((n_lead, nq), -np.inf, dtype=np.float32)
            l = np.zeros((n_lead, nq), dtype=np.float64)
            acc = np.zeros((n_lead, nq, dv), dtype=np.float64)

            for k0 in range(0, sk, k_block):
                k1 = k0 + k_block
                if k1 > sk:
                    k1 = sk
                kb = k[:, k0:k1, :]
                vb = v[:, k0:k1, :]

                scores = np.matmul(qb, np.swapaxes(kb, -1, -2))
                scores *= scale
                bm = np.max(scores, axis=-1)
                m_new = np.maximum(m, bm)

                alpha = np.exp(m - m_new)
                p = np.exp(scores - m_new[..., None])

                alpha = np.where(np.isposinf(m), np.float32(1.0), alpha)
                alpha = np.where(np.isneginf(m), np.float32(0.0), alpha)

                pos = np.isposinf(m_new)
                if pos.any():
                    p = np.where(
                        pos[..., None],
                        (scores == np.inf).astype(np.float32),
                        p,
                    )
                neg = np.isneginf(m_new)
                if neg.any():
                    p = np.where(neg[..., None], np.float32(0.0), p)

                l = l * alpha + np.sum(p, axis=-1)
                acc = acc * alpha[..., None] + np.matmul(p, vb)
                m = m_new

            inv = np.zeros((n_lead, nq), dtype=np.float64)
            np.divide(1.0, l, out=inv, where=l > 0)
            out[:, q0:q1, :] = (acc * inv[..., None]).astype(np.float32)

    return out


def kernel(q, k, v):
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)

    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("q, k and v must each have at least two dimensions")
    if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2]:
        raise ValueError("q, k and v must share their leading dimensions")

    sq, dq = q.shape[-2], q.shape[-1]
    sk, dk = k.shape[-2], k.shape[-1]
    sv, dv = v.shape[-2], v.shape[-1]
    if dq != dk:
        raise ValueError("q and k must agree on the head dimension")
    if sk != sv:
        raise ValueError("k and v must agree on the key sequence length")
    if dq <= 0:
        raise ValueError("the head dimension must be positive")

    lead = q.shape[:-2]
    out = np.empty(lead + (sq, dv), dtype=np.float32)
    if out.size == 0:
        return out
    if sk == 0:
        out.fill(np.float32(0.0))
        return out

    n_lead = 1
    for dim in lead:
        n_lead *= dim

    qf = q.reshape(n_lead, sq, dq)
    kf = k.reshape(n_lead, sk, dk)
    vf = v.reshape(n_lead, sk, dv)
    of = out.reshape(n_lead, sq, dv)

    scale = np.float32(1.0 / math.sqrt(dq))
    q_block = min(sq, 128)
    k_block = min(64, max(1, (sk + 1) // 2))

    lead_block = 32
    for i0 in range(0, n_lead, lead_block):
        i1 = i0 + lead_block
        if i1 > n_lead:
            i1 = n_lead
        of[i0:i1] = _flash_attention(
            qf[i0:i1], kf[i0:i1], vf[i0:i1], scale, q_block, k_block
        )

    return out
