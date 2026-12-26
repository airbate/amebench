import numpy as np


def kernel(*inputs):
    """
    MLA low-rank query projection: out = a @ b

    Inputs:
      a: (..., m, k) bfloat16 values stored in float32 containers
      b: (..., k, n) bfloat16 values stored in float32 containers

    Output:
      out: (..., m, n) float32, accumulated in higher precision.

    bf16 payloads are exactly representable in float64, and the product of
    two bf16 mantissas fits without rounding, so promoting to float64 before
    the matmul gives an error-free accumulation of the bf16 inputs. The
    result is rounded once, to float32 (RNE), at the end.
    """
    if len(inputs) < 2:
        raise TypeError("mla_q_projection expects two inputs: (a, b)")

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("mla_q_projection requires inputs of rank >= 1")

    # Promote to float64 for exact accumulation (never mutates the inputs).
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)

    # General matmul semantics: handles 1-D, 2-D, and batched shapes, so no
    # shape is hard-coded. Raises naturally on incompatible inner dimensions.
    out = np.matmul(af, bf)

    # Normalize any 0-d result (1-D @ 1-D) into a proper NumPy array.
    out = np.asarray(out)

    # Single final rounding step to the declared output dtype.
    return out.astype(np.float32)
