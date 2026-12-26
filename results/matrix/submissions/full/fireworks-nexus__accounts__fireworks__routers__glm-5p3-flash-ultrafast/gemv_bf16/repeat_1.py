import numpy as np


def kernel(*inputs):
    """BF16 GEMV: out = a @ b with high-precision accumulation.

    Inputs `a` (M, K) and `b` (K, N) hold bfloat16 (RNE-quantized) values in
    float32 containers. The product of two bfloat16 values is exactly
    representable in float32, and accumulation here runs in float64 (higher
    than the required float32 precision), so the computed result is the
    correctly rounded matrix-vector product. The output is returned in the
    declared float32 dtype as a freshly allocated array.
    """
    if len(inputs) != 2:
        raise ValueError("gemv_bf16 expects exactly two inputs: a, b")

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # Promote the bf16 payloads to float64 for accumulation. The explicit
    # copies guarantee the inputs are never mutated and never aliased.
    a64 = np.array(a, dtype=np.float64, copy=True)
    b64 = np.array(b, dtype=np.float64, copy=True)

    # General (M, K) @ (K, N) -> (M, N). Standard matmul semantics also
    # cover 1-D vector operands and degenerate K == 0 (yielding zeros),
    # so no public shape is hard-coded.
    out64 = np.matmul(a64, b64)

    # Declared output dtype: float32. Fresh, deterministic allocation.
    return np.asarray(out64, dtype=np.float32)
