import numpy as np


def kernel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("gemm_bf16 expects 2-D matrix inputs")
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            "incompatible inner dimensions: %d vs %d" % (a.shape[1], b.shape[0])
        )

    # Inputs are RNE-quantized bfloat16 values stored in float32 containers.
    # Upcast to float64 so the dot-product accumulation runs at higher
    # precision than the fp32 storage (products of bf16 values are exact in
    # fp32; float64 removes any summation-order rounding as well), then round
    # the finished result once to the declared fp32 output dtype.
    a64 = a.astype(np.float64, copy=True)
    b64 = b.astype(np.float64, copy=True)

    acc = np.matmul(a64, b64)

    out = np.ascontiguousarray(acc, dtype=np.float32)
    return out
