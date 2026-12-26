import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("matmul_bf16 expects exactly two inputs")
    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul_bf16 expects 2D inputs")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner dimensions must match")
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.float32)
    np.matmul(a, b, out=out)
    return out
