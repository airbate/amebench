import numpy as np


def kernel(*inputs):
    x, gate, up = inputs

    x64 = np.asarray(x, dtype=np.float64)
    gate64 = np.asarray(gate, dtype=np.float64)
    up64 = np.asarray(up, dtype=np.float64)

    gate_proj = np.matmul(x64, gate64)
    up_proj = np.matmul(x64, up64)

    # Stable SiLU: g * sigmoid(g)
    abs_g = np.abs(gate_proj)
    exp_neg_abs = np.exp(-abs_g)
    sigmoid = np.where(
        gate_proj >= 0.0,
        1.0 / (1.0 + exp_neg_abs),
        exp_neg_abs / (1.0 + exp_neg_abs),
    )

    out = gate_proj * sigmoid * up_proj
    return np.asarray(out, dtype=np.float32)
