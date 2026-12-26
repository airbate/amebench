import numpy as np


def kernel(a, b):
    """BF16 general matrix multiply with high-precision accumulation.

    Inputs are bfloat16 values (RNE-quantized) held in float32 containers,
    with shapes (M, K) and (K, N). Each product of two bf16 values is exactly
    representable in fp32 (8-bit mantissas), so promoting to float64 makes the
    accumulation essentially exact; the result is rounded to the declared
    float32 output dtype with round-to-nearest-even.
    """
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    # Promote operands to float64 for accumulation (never mutating inputs).
    a_f64 = a_arr.astype(np.float64, copy=False)
    b_f64 = b_arr.astype(np.float64, copy=False)

    # General GEMM over arbitrary valid shapes (also handles stacked/1-D cases
    # with standard matmul semantics). Allocates a fresh output array.
    out_f64 = np.matmul(a_f64, b_f64)

    # New FP32 array, RNE-rounded; never a view or alias of the inputs.
    return out_f64.astype(np.float32)
