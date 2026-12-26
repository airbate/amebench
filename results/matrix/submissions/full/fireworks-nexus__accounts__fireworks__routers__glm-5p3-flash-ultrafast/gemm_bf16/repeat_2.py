import numpy as np


def kernel(a, b):
    """BF16 general matrix multiply with FP32 accumulation and FP32 output.

    Inputs are RNE-quantized bfloat16 values delivered in float32 containers.
    Every bfloat16 value is exactly representable in float64, and the product
    of two bfloat16 values (8-bit mantissas) is also exact in float64, so
    widening to float64 and accumulating there gives a correctly-rounded,
    order-stable result that is then rounded once to the declared float32
    output dtype. Works for any compatible (M, K) x (K, N) shapes.
    """
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError(
            "gemm_bf16 expects 2-D matrix inputs, got ndim=%d and ndim=%d"
            % (a_arr.ndim, b_arr.ndim)
        )
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            "incompatible GEMM shapes: a%r x b%r"
            % (a_arr.shape, b_arr.shape)
        )

    # Exact widening copies (never mutate or alias the inputs).
    a64 = a_arr.astype(np.float64, copy=True)
    b64 = b_arr.astype(np.float64, copy=True)

    # FP64 accumulation: exact for bf16 operands, deterministic, and at or
    # above the precision floor required by the contract.
    out64 = np.matmul(a64, b64)

    # Single RNE rounding to the declared output dtype; always a fresh array.
    return out64.astype(np.float32, copy=True)
