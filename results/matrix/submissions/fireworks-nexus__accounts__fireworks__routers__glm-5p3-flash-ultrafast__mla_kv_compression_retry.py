import numpy as np


def kernel(a, b):
    """
    mla_kv_compression: out = a @ b

    Inputs `a` and `b` are bfloat16 values stored in float32 containers
    (already RNE-quantized). The products of two bf16 values are exact in
    float64, and accumulation is done in float64 (higher precision than the
    required FP32 accumulation) before the result is rounded once to the
    declared float32 output dtype.

    General path: supports any valid shapes for a matmul-like contraction
    (2-D x 2-D, batched stacks, or 1-D vector forms), matching np.matmul
    semantics. Inputs are never mutated; the returned array is freshly
    allocated.
    """
    # View inputs as float32 without mutating them. If a caller ever hands us
    # a genuine bf16 dtype, this also widens it safely to float32.
    a_f32 = np.asarray(a, dtype=np.float32)
    b_f32 = np.asarray(b, dtype=np.float32)

    # Promote to float64 for exact products and high-precision accumulation.
    # astype copies by default, so the original inputs are never touched.
    a_acc = a_f32.astype(np.float64)
    b_acc = b_f32.astype(np.float64)

    if a_acc.ndim >= 1 and b_acc.ndim >= 2:
        if a_acc.shape[-1] != b_acc.shape[-2]:
            raise ValueError(
                "mla_kv_compression: incompatible contraction dimensions "
                f"{a_acc.shape} x {b_acc.shape}"
            )

    out64 = np.matmul(a_acc, b_acc)

    # Single rounding to the declared output dtype; fresh allocation.
    return np.array(out64, dtype=np.float32)
