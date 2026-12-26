import numpy as np


def kernel(*inputs):
    """BF16 x BF16 matrix multiply with FP32 accumulation and FP32 output.

    The bfloat16 operands arrive as RNE-quantized values stored in float32
    containers, so their float32 payloads are exact. The products of two
    bfloat16 values are exactly representable in float32/float64, and the
    accumulation is performed in float64 (>= float32 precision) for a
    deterministic, order-stable result. The final result is rounded to the
    declared float32 output dtype.

    Works for the declared shapes and any other valid matmul shapes
    (inner dimensions must agree; batch dimensions broadcast per
    numpy.matmul semantics).
    """
    if len(inputs) != 2:
        raise ValueError("matmul_bf16 expects exactly two inputs: a, b")
    a, b = inputs

    # Private high-precision copies; inputs are never mutated or aliased.
    a64 = np.asarray(a).astype(np.float64, copy=True)
    b64 = np.asarray(b).astype(np.float64, copy=True)

    # Validates shape compatibility (raises on mismatch), handles K == 0
    # by producing zeros, and supports general/batched shapes.
    out64 = np.matmul(a64, b64)

    # New, contiguous float32 array with the declared output dtype.
    return out64.astype(np.float32)
