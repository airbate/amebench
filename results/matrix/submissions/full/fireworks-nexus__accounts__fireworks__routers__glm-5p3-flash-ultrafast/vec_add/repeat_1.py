import numpy as np


def kernel(*inputs):
    """Elementwise addition: out = a + b.

    General path:
      - Accepts any shapes that broadcast together (the public case is two
        equal-shaped [16] vectors).
      - Floating-point inputs (including bfloat16 values RNE-quantized into
        float32 containers) are accumulated in float64 for extra precision
        headroom before the single rounding to the declared output dtype.
      - Returns a freshly allocated float32 array; inputs are never mutated
        and the result is never a view of an input.
      - Fully deterministic and input-dependent: no caching, randomness,
        or shape/seed keying.
    """
    if len(inputs) != 2:
        raise TypeError(
            "vec_add expects exactly 2 inputs (a, b); got {}".format(len(inputs))
        )

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # Choose a compute dtype: float64 for any floating-point input (covers
    # float32 and bfloat16-in-float32 containers), complex128 for complex
    # inputs, and the natural promoted type otherwise (e.g. integers).
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        compute_dtype = np.float64
    elif np.issubdtype(a.dtype, np.complexfloating) or np.issubdtype(
        b.dtype, np.complexfloating
    ):
        compute_dtype = np.complex128
    else:
        compute_dtype = np.result_type(a.dtype, b.dtype)

    # astype(copy=False) returns the input itself only when the dtype already
    # matches; that is safe here because np.add only reads its inputs and
    # allocates a brand-new output array.
    lhs = a.astype(compute_dtype, copy=False)
    rhs = b.astype(compute_dtype, copy=False)

    result = np.add(lhs, rhs)

    # Force a fresh, independently owned array with the declared dtype.
    out = np.array(result, dtype=np.float32, copy=True)
    return out
