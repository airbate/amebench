import numpy as np


def kernel(*inputs):
    """Elementwise addition: out = a + b.

    General path: works for any broadcast-compatible shapes, not just the
    published ones. Computes in float32 (IEEE round-to-nearest) for float32
    inputs, or in higher precision otherwise, and returns a newly allocated
    float32 array. Inputs are never mutated, and the result never aliases
    or views an input.
    """
    if len(inputs) != 2:
        raise ValueError(
            "vec_add expects exactly 2 inputs (a, b), got %d" % len(inputs)
        )
    a, b = inputs

    a = np.asarray(a)
    b = np.asarray(b)

    # Elementwise addition. NumPy allocates a fresh result array here, so
    # the inputs are left untouched and the output does not share memory
    # with either input.
    out = a + b

    # Guarantee the declared output dtype. For float32 inputs the sum above
    # is already computed and rounded in float32; for any wider input dtype
    # the accumulation happened at even higher precision before this final
    # cast, so precision is always float32 or better.
    if out.dtype != np.float32:
        out = out.astype(np.float32)

    return out
