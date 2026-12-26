import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemm_bf16 expects exactly two inputs")
    a = np.asarray(inputs[0], dtype=np.float64)
    b = np.asarray(inputs[1], dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be 2-D arrays")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner dimensions must match")
    result = np.dot(a, b)
    return np.asarray(result, dtype=np.float32).copy()
