import numpy as np


def kernel(*inputs):
    x, gate, up = inputs

    x_f = np.asarray(x, dtype=np.float64)
    gate_f = np.asarray(gate, dtype=np.float64)
    up_f = np.asarray(up, dtype=np.float64)

    gate_proj = np.matmul(x_f, gate_f)
    up_proj = np.matmul(x_f, up_f)

    exp_neg_abs = np.exp(-np.abs(gate_proj))
    denom = 1.0 + exp_neg_abs
    sigmoid = np.where(
        gate_proj >= 0.0,
        1.0 / denom,
        exp_neg_abs / denom,
    )

    result = gate_proj * sigmoid * up_proj
    return np.array(result, dtype=np.float32, copy=True)
