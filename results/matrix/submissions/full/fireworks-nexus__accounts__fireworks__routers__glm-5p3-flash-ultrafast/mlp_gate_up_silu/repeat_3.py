import numpy as np


def _sigmoid(z):
    # Numerically stable logistic function: sigmoid(z) = 0.5 * (1 + tanh(z/2)).
    # tanh is accurate and overflow-free over the full float range.
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def kernel(x, gate, up):
    """Fused SwiGLU MLP operator.

    Computes: out = silu(x @ gate) * (x @ up)
    where silu(z) = z * sigmoid(z).

    Inputs may be bfloat16 payloads stored in float32 containers; bfloat16
    values are exactly representable in float32/float64, so promoting to
    float64 for the matmul accumulation and activation loses no information.
    The result is returned as a new float32 array of shape (..., N).
    """
    x = np.asarray(x)
    gate = np.asarray(gate)
    up = np.asarray(up)

    if x.ndim < 1 or gate.ndim != 2 or up.ndim != 2:
        raise ValueError(
            "mlp_gate_up_silu expects x with shape (..., K) and gate/up with shape (K, N)"
        )
    if x.shape[-1] != gate.shape[0] or x.shape[-1] != up.shape[0]:
        raise ValueError("incompatible inner dimensions for mlp_gate_up_silu")

    # High-precision accumulation path (general for any valid shapes).
    x64 = x.astype(np.float64, copy=False)
    g64 = gate.astype(np.float64, copy=False)
    u64 = up.astype(np.float64, copy=False)

    a = np.matmul(x64, g64)  # gate projection, shape (..., N)
    b = np.matmul(x64, u64)  # up projection, shape (..., N)

    # SiLU activation on the gate projection, then elementwise multiply.
    out = a * _sigmoid(a) * b

    return np.asarray(out, dtype=np.float32)
