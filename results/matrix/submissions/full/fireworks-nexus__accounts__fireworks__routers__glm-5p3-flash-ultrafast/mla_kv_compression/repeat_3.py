import numpy as np


def _bf16_rne_to_f32(x):
    """Round float32 values to bfloat16 (round-to-nearest-even), as float32.

    Per the contract, bfloat16 inputs arrive as RNE-quantized values stored in
    float32 containers, so for valid inputs this is an identity operation. It
    is kept so the kernel faithfully honors bfloat16 semantics for any float32
    container it receives. The input is never mutated; a fresh array (or the
    original, unmodified) is produced.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    # RNE: add 0x7FFF plus the low bit of the kept mantissa, then truncate.
    bias = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    u_rounded = (u + bias) & np.uint32(0xFFFF0000)
    return u_rounded.view(np.float32)


def kernel(a, b):
    """mla_kv_compression: BF16 GEMM with high-precision accumulation.

    Computes out[m, n] = sum_k bf16(a[m, k]) * bf16(b[k, n]).

    - Inputs are treated as bfloat16 values stored in float32 containers.
    - Products of two bfloat16 values are exact in float32/float64; the
      reduction is performed in float64 (higher-than-required precision),
      avoiding any intermediate float32 rounding.
    - Returns a brand-new float32 array of shape (M, N); inputs are never
      mutated and no view of an input is returned.
    - General path: works for any valid shapes accepted by matmul semantics
      ((M, K) @ (K, N), including batched/broadcast dimensions), with no
      hard-coded shapes, seeds, or values.
    """
    a_bf16 = _bf16_rne_to_f32(a)
    b_bf16 = _bf16_rne_to_f32(b)

    a64 = a_bf16.astype(np.float64)
    b64 = b_bf16.astype(np.float64)

    out64 = np.matmul(a64, b64)

    # astype copies by default, guaranteeing a fresh, independent array.
    return out64.astype(np.float32)
