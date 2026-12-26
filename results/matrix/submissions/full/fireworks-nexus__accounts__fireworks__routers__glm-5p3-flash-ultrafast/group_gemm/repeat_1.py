import numpy as np


def kernel(*inputs):
    """Batched grouped matrix multiplication.

    For inputs a with shape (..., M, K) and b with shape (..., K, N),
    computes out[..., i, j] = sum_k a[..., i, k] * b[..., k, j] over the
    leading batch dimensions (which broadcast like np.matmul).

    Accumulation is performed in float64 for numerical robustness, and the
    result is returned as a new float32 array with the declared shape.
    """
    if len(inputs) != 2:
        raise ValueError("group_gemm expects exactly two inputs: a and b")

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("group_gemm requires inputs with at least 2 dimensions")

    # Work on private copies in higher precision; never mutate or alias inputs.
    a64 = a.astype(np.float64, copy=True)
    b64 = b.astype(np.float64, copy=True)

    # Batched matmul with broadcasting over leading group dimensions.
    out64 = np.matmul(a64, b64)

    # Fresh contiguous float32 output of the declared dtype.
    return out64.astype(np.float32, copy=True)
