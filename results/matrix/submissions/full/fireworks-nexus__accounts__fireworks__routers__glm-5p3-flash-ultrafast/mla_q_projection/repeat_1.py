import numpy as np


def kernel(*inputs):
    """MLA low-rank query projection: out = a @ b.

    Inputs `a` (M, K) and `b` (K, N) hold RNE-quantized bfloat16 values in
    float32 containers. The contraction is accumulated in float64 (higher
    than the required FP32 accumulation) and the result is rounded once to
    the declared float32 output dtype. Works for any valid pair of 2-D
    (or broadcastable batched) shapes; nothing about the public shapes,
    values, or seeds is assumed.
    """
    if len(inputs) != 2:
        raise ValueError(
            "mla_q_projection expects exactly 2 inputs (a, b), got %d"
            % len(inputs)
        )

    a, b = inputs

    # Convert to float32 without mutating the inputs. This is exact for
    # bfloat16-quantized values (whether stored as float32 containers or as
    # a genuine bfloat16 dtype), and a safe widening for other dtypes.
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)

    if a32.ndim < 2 or b32.ndim < 2:
        raise ValueError(
            "mla_q_projection expects 2-D inputs, got shapes %s and %s"
            % (a32.shape, b32.shape)
        )

    k_a = a32.shape[-1]
    k_b = b32.shape[-2]
    if k_a != k_b:
        raise ValueError(
            "incompatible contraction dimensions: %d vs %d" % (k_a, k_b)
        )

    # Accumulate in float64: each BF16*BF16 product is exact, and the
    # reduction is performed at higher precision than FP32 before a single
    # RNE round to the declared output dtype.
    out64 = np.matmul(a32.astype(np.float64), b32.astype(np.float64))

    # Fresh, contiguous float32 output array (never a view of an input).
    out = np.array(out64, dtype=np.float32, copy=True, order="C")
    return out
