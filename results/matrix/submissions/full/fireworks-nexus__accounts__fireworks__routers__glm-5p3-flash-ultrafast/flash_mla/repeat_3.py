import numpy as np


def kernel(*inputs):
    """Flash-MLA style scaled dot-product attention.

    q: (..., Sq, Dqk), k: (..., Sk, Dqk), v: (..., Sk, Dv)
    out: (..., Sq, Dv) = softmax(q @ k^T / sqrt(Dqk), axis=-1) @ v

    Computed with the standard numerically stable (online-equivalent)
    softmax formulation; accumulation is done in double precision so
    bfloat16-quantized inputs and float32 tolerances are handled safely.
    """
    q = np.asarray(inputs[0])
    k = np.asarray(inputs[1])
    v = np.asarray(inputs[2])

    out_dtype = np.dtype(np.float32)

    # Higher-precision working copies (never mutated, never returned).
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)

    head_dim = qf.shape[-1]
    scale = 1.0 / np.sqrt(float(head_dim))

    # Attention scores: (..., Sq, Sk)
    scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * scale

    if scores.shape[-1] == 0:
        # No keys to attend over: output is zero.
        out = np.zeros(qf.shape[:-1] + vf.shape[-1:], dtype=np.float64)
        return out.astype(out_dtype)

    # Numerically stable softmax over the key dimension.
    row_max = np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(scores - row_max)
    denom = np.sum(exps, axis=-1, keepdims=True)
    denom = np.where(denom > 0.0, denom, np.float64(1.0))
    probs = exps / denom

    # Weighted sum of values: (..., Sq, Dv)
    out = np.matmul(probs, vf)

    return out.astype(out_dtype)
