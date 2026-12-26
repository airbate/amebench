import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("matmul_bf16 expects exactly two inputs")
    a = np.asarray(inputs[0], dtype=np.float32)
    b = np.asarray(inputs[1], dtype=np.float32)
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("inputs must have at least one dimension")
    out = np.matmul(a, b)
    return np.array(out, dtype=np.float32, copy=True)
