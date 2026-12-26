import numpy as np


def _bf16_rne_to_f32(x):
    # Inputs are bf16 (RNE-quantized) values stored in float32 containers.
    # Re-applying RNE quantization is an exact no-op on valid inputs and
    # keeps the kernel honest if a container value is not exactly bf16.
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    u = (u + np.uint64(0x7FFF) + lsb) & np.uint64(0xFFFF0000)
    return u.astype(np.uint32).view(np.float32)


def kernel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    af = _bf16_rne_to_f32(a)
    bf = _bf16_rne_to_f32(b)
    # General matmul path: works for (M, K) x (K, N) and batched shapes.
    # FP32 accumulation via float32 matmul, FP32 output.
    out = np.matmul(af, bf)
    return np.asarray(out, dtype=np.float32)
