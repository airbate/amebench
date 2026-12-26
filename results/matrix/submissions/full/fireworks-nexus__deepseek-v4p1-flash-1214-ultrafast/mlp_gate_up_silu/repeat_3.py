import numpy as np

def kernel(*inputs):
    x, gate, up = inputs
    x = np.asarray(x, dtype=np.float32)
    gate = np.asarray(gate, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)

    gate_proj = np.matmul(x, gate)
    up_proj = np.matmul(x, up)

    abs_g = np.abs(gate_proj)
    e = np.exp(-abs_g)
    one = np.float32(1.0)
    sigmoid = np.where(
        gate_proj >= 0,
        one / (one + e),
        e / (one + e),
    )

    out = (gate_proj * sigmoid) * up_proj
    return np.asarray(out, dtype=np.float32)
