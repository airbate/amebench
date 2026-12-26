import numpy as np


def kernel(*inputs):
    """Elementwise addition: out = a + b.

    General path:
      - Accepts any two NumPy-compatible arrays (public case: two float32
        vectors of length 16).
      - Broadcasts the inputs against each other, so equal-shaped vectors
        (and other broadcastable valid shapes) are handled.
      - Accumulates in float64 (higher precision than the declared float32
        output) before casting down, which comfortably satisfies the stated
        rtol/atol tolerances.
      - Returns a brand-new float32 array; inputs are never mutated and the
        result never aliases an input.

    bfloat16 inputs, when presented as RNE-quantized values in float32
    containers, are summed in float64 and rounded once to float32 on return.
    """
    if len(inputs) != 2:
        raise ValueError(
            "vec_add expects exactly 2 inputs (a, b), got %d" % len(inputs)
        )

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # Higher-precision accumulation: promote to float64, add, then round once
    # to the declared float32 output dtype.
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)

    acc = np.add(a64, b64)  # new array; broadcasted shape of a and b

    out = np.ascontiguousarray(acc, dtype=np.float32)
    return out
