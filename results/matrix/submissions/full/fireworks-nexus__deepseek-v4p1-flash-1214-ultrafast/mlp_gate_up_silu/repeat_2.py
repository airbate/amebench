import numpy as np

def kernel(*inputs):
    x, gate, up = inputs
    x64 = np.asarray(x, dtype=np.float64)
    gate64 = np.asarray(gate, dtype=np.float64)
    up64 = np.asarray(up, dtype=np.float64)

    gate_proj = np.matmul(x64, gate64)
    up_proj = np.matmul(x64, up64)

    sigmoid = 0.5 * (1.0 + np.tanh(0.5 * gate_proj))
    silu = gate_proj * sigmoid
    out = silu * up_proj

    return np.asarray(out, dtype=np.float32)
