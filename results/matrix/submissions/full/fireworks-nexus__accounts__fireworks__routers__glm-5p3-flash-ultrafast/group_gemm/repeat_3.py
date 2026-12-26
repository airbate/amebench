import numpy as np


def kernel(*inputs):
    """Batched grouped matrix multiplication.

    Computes out[g] = a[g] @ b[g] for each group g, with NumPy-style
    broadcasting over leading batch dimensions for stacked/broadcastable
    inputs. Works for any valid shapes (..., M, K) x (..., K, N).

    Accumulation is performed in float64 (higher precision than the
    float32/bf16-container inputs) and the result is rounded once to the
    declared float32 output dtype, so the stated rtol/atol tolerances are
    met without any precision tricks. Inputs are never mutated; the
    returned array is a freshly allocated, input-independent-of-view
    float32 ndarray.
    """
    if len(inputs) != 2:
        raise ValueError(
            "group_gemm expects exactly 2 inputs (a, b), got %d" % len(inputs)
        )
    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(
            "group_gemm expects at least 2-D inputs, got shapes %r and %r"
            % (a.shape, b.shape)
        )
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            "group_gemm inner-dimension mismatch: a.shape[-1]=%r vs "
            "b.shape[-2]=%r for a.shape=%r, b.shape=%r"
            % (a.shape[-1], b.shape[-2], a.shape, b.shape)
        )

    # Private float64 copies: guarantees the inputs are not mutated and
    # gives a deterministic, high-precision reduction order.
    a64 = np.array(a, dtype=np.float64, copy=True)
    b64 = np.array(b, dtype=np.float64, copy=True)

    # Batched/grouped matmul with broadcasting over leading batch dims:
    # (..., M, K) @ (..., K, N) -> (..., M, N)
    out64 = np.matmul(a64, b64)

    # Freshly allocated output in the declared dtype and shape.
    out = np.ascontiguousarray(out64.astype(np.float32, copy=True))
    return out
