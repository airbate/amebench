import numpy as np


def kernel(*inputs):
    """BF16 low-rank query projection: out = a @ b with FP32 accumulation."""
    if len(inputs) != 2:
        raise ValueError("mla_q_projection expects exactly two inputs: a and b")

    a, b = inputs

    # Inputs are RNE-quantized bfloat16 values held in float32 containers, so
    # widening to float32 is exact. A float32 matmul keeps both the products
    # and the running accumulation in single precision, as the contract asks.
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)

    if a32.ndim != 2 or b32.ndim != 2:
        raise ValueError("mla_q_projection expects 2-D inputs")
    if a32.shape[1] != b32.shape[0]:
        raise ValueError(
            "mla_q_projection requires a.shape[1] == b.shape[0], got "
            f"{a32.shape} and {b32.shape}"
        )

    out = np.matmul(a32, b32)
    return np.asarray(out, dtype=np.float32)
