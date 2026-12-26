import numpy as np


def kernel(*inputs):
    """
    BF16 matrix-vector product with FP32 accumulation and output.

    Inputs (NumPy arrays, YAML order):
        a: bfloat16 values stored in float32 containers, shape (1, K) (or (K,))
        b: bfloat16 values stored in float32 containers, shape (K, N)

    Output:
        out: float32, shape (1, N)

    Notes:
        - bfloat16 inputs are RNE-quantized values stored in float32 containers,
          so reading them as float32 is exact.
        - Products of two bf16-quantized values are exactly representable in
          float32 (and float64); accumulation is done in float64 so the sum is
          essentially exactly rounded, comfortably within the float32 tolerances.
        - Fully general over K and N; no hard-coded shapes.
    """
    a = np.asarray(inputs[0])
    b = np.asarray(inputs[1])

    # Read the bf16-quantized payloads exactly (they live in float32 containers).
    a32 = a.astype(np.float32, copy=False)
    b32 = b.astype(np.float32, copy=False)

    # Promote to float64 for high-precision accumulation.
    a64 = a32.astype(np.float64)
    b64 = b32.astype(np.float64)

    # Normalize a 1-D vector input to a row vector so the output is (1, N),
    # matching the declared output rank; 2-D (1, K) inputs pass through.
    if a64.ndim == 1:
        a64 = a64.reshape(1, -1)

    # GEMV: (1, K) @ (K, N) -> (1, N), accumulated in float64.
    out64 = a64 @ b64

    # Fresh float32 output array (never a view of any input).
    out = np.array(out64, dtype=np.float32, copy=True)
    return out
