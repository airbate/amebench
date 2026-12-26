import numpy as np

def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("kernel expects exactly two inputs: a and b")
    a, b = inputs
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    a64 = a_arr.astype(np.float64, copy=False)
    b64 = b_arr.astype(np.float64, copy=False)

    if a64.ndim == 2 and b64.ndim == 2:
        if a64.shape[1] != b64.shape[0]:
            raise ValueError("incompatible shapes for matrix multiplication")
        out = np.matmul(a64, b64)
    elif a64.ndim == 1 and b64.ndim == 2:
        if a64.shape[0] != b64.shape[0]:
            raise ValueError("incompatible shapes for vector-matrix multiplication")
        out = np.matmul(a64, b64)
    elif a64.ndim == 2 and b64.ndim == 1:
        if a64.shape[1] != b64.shape[0]:
            raise ValueError("incompatible shapes for matrix-vector multiplication")
        out = np.matmul(a64, b64)
    elif a64.ndim == 1 and b64.ndim == 1:
        if a64.shape[0] != b64.shape[0]:
            raise ValueError("incompatible shapes for dot product")
        out = np.dot(a64, b64)
    else:
        out = np.matmul(a64, b64)

    return np.array(out, dtype=np.float32, copy=True)
