import numpy as np


def _to_float64(x):
    """Return a float64 view/copy of an input without mutating it."""
    arr = np.asarray(x)
    if arr.dtype == np.uint16:
        # Raw bfloat16 bit patterns: widen the exponent/mantissa field.
        bits = arr.astype(np.uint32) << np.uint32(16)
        return bits.view(np.float32).astype(np.float64)
    return arr.astype(np.float64, copy=False)


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemv_bf16 expects exactly two inputs: a and b")

    a = _to_float64(inputs[0])
    b = _to_float64(inputs[1])

    if a.ndim == 1 and b.ndim == 2:
        # Row-vector convention: keep the leading dimension of the output.
        a = a.reshape(1, a.shape[0])

    if a.ndim != 2:
        raise ValueError("input 'a' must be a 2-D array")
    if b.ndim not in (1, 2):
        raise ValueError("input 'b' must be a 1-D or 2-D array")
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            "incompatible shapes for gemv_bf16: "
            f"a has shape {a.shape}, b has shape {b.shape}"
        )

    # BF16 values are exactly representable in float64, so the products and
    # their accumulation are carried out at higher precision than required.
    out = np.matmul(a, b)

    return np.asarray(out, dtype=np.float32).astype(np.float32, copy=True)
