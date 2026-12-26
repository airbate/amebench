import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("mla_q_projection expects exactly two inputs")
    a, b = inputs
    a_f32 = np.asarray(a, dtype=np.float32)
    b_f32 = np.asarray(b, dtype=np.float32)

    if a_f32.ndim == 2 and b_f32.ndim == 2:
        m, k = a_f32.shape
        k2, n = b_f32.shape
        if k != k2:
            raise ValueError("inner dimensions must match")
        out = np.zeros((m, n), dtype=np.float32)
        for kk in range(k):
            out += a_f32[:, kk:kk + 1] * b_f32[kk:kk + 1, :]
        return np.array(out, dtype=np.float32, copy=True)

    out = np.matmul(a_f32, b_f32)
    return np.array(out, dtype=np.float32, copy=True)
