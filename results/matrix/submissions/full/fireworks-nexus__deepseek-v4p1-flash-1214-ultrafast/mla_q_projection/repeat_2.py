import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("mla_q_projection expects exactly two inputs")
    a, b = inputs
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("inputs must be 2D matrices")
    if a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix shapes")
    out = np.matmul(a, b)
    return np.asarray(out, dtype=np.float32)
