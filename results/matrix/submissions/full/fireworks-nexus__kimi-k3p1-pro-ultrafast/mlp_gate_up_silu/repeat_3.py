import numpy as np


def kernel(*inputs):
    x, gate, up = inputs

    x = np.asarray(x, dtype=np.float64)
    gate = np.asarray(gate, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    gate_proj = np.matmul(x, gate)
    up_proj = np.matmul(x, up)

    # Compute SiLU stably without overflowing exp for large negative inputs.
    activated = np.empty_like(gate_proj)
    nonnegative = gate_proj >= 0.0

    z = gate_proj[nonnegative]
    activated[nonnegative] = z / (1.0 + np.exp(-z))

    z = gate_proj[~nonnegative]
    exp_z = np.exp(z)
    activated[~nonnegative] = z * exp_z / (1.0 + exp_z)

    return np.asarray(activated * up_proj, dtype=np.float32)
