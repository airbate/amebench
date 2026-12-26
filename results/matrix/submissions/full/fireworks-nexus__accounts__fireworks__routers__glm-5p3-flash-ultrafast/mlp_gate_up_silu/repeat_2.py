import numpy as np


def _silu(z):
    # Numerically stable SiLU: z * sigmoid(z)
    # sigmoid(z) = 1/(1+exp(-z)) for z >= 0, exp(z)/(1+exp(z)) for z < 0
    t = np.exp(-np.abs(z))
    sig = np.where(z >= 0.0, 1.0 / (1.0 + t), t / (1.0 + t))
    return z * sig


def kernel(x, gate, up):
    """
    Fused SwiGLU: out = silu(x @ gate) * (x @ up)

    Inputs are bfloat16 values stored in float32 containers (already
    RNE-quantized, hence exactly representable). All arithmetic is done
    in float64 (>= float32 accumulation) and the result is returned as
    the declared float32 output dtype.
    """
    x64 = np.asarray(x, dtype=np.float64)
    g64 = np.asarray(gate, dtype=np.float64)
    u64 = np.asarray(up, dtype=np.float64)

    # General path: x is (..., K), gate/up are (K, N); matmul broadcasts
    # over any leading batch dimensions of x.
    z_gate = np.matmul(x64, g64)
    z_up = np.matmul(x64, u64)

    out = _silu(z_gate) * z_up

    # Fresh float32 array; never a view of any input.
    return np.array(out, dtype=np.float32)
