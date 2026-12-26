import numpy as np


def kernel(*inputs):
    if len(inputs) != 2:
        raise ValueError("gemv_bf16 expects exactly two inputs: a, b")

    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # Promote 1-D operands to 2-D so a single general matmul path covers
    # matrix-vector, vector-matrix, and dot-product variants.
    squeeze_m = False
    squeeze_n = False
    if a.ndim == 1:
        a2 = a.reshape(1, -1)
        squeeze_m = True
    else:
        a2 = a
    if b.ndim == 1:
        b2 = b.reshape(-1, 1)
        squeeze_n = True
    else:
        b2 = b

    if a2.ndim != 2 or b2.ndim != 2:
        raise ValueError("gemv_bf16 expects 1-D or 2-D operands")
    if a2.shape[1] != b2.shape[0]:
        raise ValueError(
            "incompatible shapes for gemv: %r vs %r" % (a2.shape, b2.shape)
        )

    # Inputs are RNE-quantized bf16 values held in float32 containers; use
    # them as-is and accumulate in float64 (higher than the required fp32)
    # so the result is deterministic and well inside the fp32 tolerances
    # regardless of the oracle's summation order.
    acc = a2.astype(np.float64) @ b2.astype(np.float64)

    # Round-to-nearest-even down to the declared output dtype.
    out = acc.astype(np.float32)

    # Restore the natural rank for 1-D operands.
    if squeeze_m and squeeze_n:
        out = out.reshape(())
    elif squeeze_m or squeeze_n:
        out = out.reshape(-1)

    # Return a fresh, input-independent buffer (never a view of an input).
    return np.array(out, dtype=np.float32, copy=True, order="C")
