import numpy as np


def kernel(*inputs):
    """Batched grouped matrix multiplication (CPU).

    a: (..., M, K), b: (..., K, N)  ->  out: (..., M, N)
    out[..., i, j] = sum_k a[..., i, k] * b[..., k, j]

    The leading (group/batch) dimensions follow NumPy matmul broadcasting
    semantics, so any valid stacked group shapes are handled generically.
    Accumulation is performed in float64 (higher precision than the required
    float32; bf16-quantized values stored in float32 convert exactly), and
    the result is returned as a brand-new float32 array of the declared shape.
    """
    if len(inputs) != 2:
        raise TypeError(
            "group_gemm expects exactly two inputs (a, b), got %d" % (len(inputs),)
        )

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("group_gemm inputs must be at least 1-D")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            "group_gemm contraction dimension mismatch: a.shape[-1]=%d, "
            "b.shape[-2]=%d" % (a.shape[-1], b.shape[-2])
        )

    # Exact conversion to a higher-precision working type (never mutates or
    # views the inputs; copy=True guarantees fresh storage).
    a64 = a.astype(np.float64, copy=True)
    b64 = b.astype(np.float64, copy=True)

    # Batched (grouped) matmul with broadcasting over the group dimensions:
    # (..., M, K) @ (..., K, N) -> (..., M, N)
    out64 = np.matmul(a64, b64)

    # Fresh output array with the declared dtype and shape.
    return out64.astype(np.float32)
