import numpy as np


def kernel(a, b):
    """mla_kv_compression: compressed KV projection (general matrix multiply).

    a: (..., M, K) bfloat16 values stored in float32 containers
    b: (..., K, N) bfloat16 values stored in float32 containers
    returns: (..., M, N) float32

    Each product of two bfloat16 values is exactly representable in float32
    (and float64). Accumulation is performed in float64, which is at or above
    the required float32 accumulation precision, and the result is rounded
    once to the declared float32 output dtype.
    """
    # Normalize inputs to float32 containers without mutating them.
    # (astype with copy=True always produces fresh arrays.)
    a32 = np.asarray(a, dtype=np.float32).astype(np.float32, copy=True)
    b32 = np.asarray(b, dtype=np.float32).astype(np.float32, copy=True)

    if a32.ndim < 2 or b32.ndim < 2:
        raise ValueError("mla_kv_compression expects 2-D (or batched 2-D) inputs")

    # Promote to float64 for high-precision accumulation.
    a64 = a32.astype(np.float64, copy=True)
    b64 = b32.astype(np.float64, copy=True)

    # General matmul path: supports any compatible shapes, including batched.
    out64 = np.matmul(a64, b64)

    # Single rounding to the declared output dtype; fresh array, never a view.
    return out64.astype(np.float32)
