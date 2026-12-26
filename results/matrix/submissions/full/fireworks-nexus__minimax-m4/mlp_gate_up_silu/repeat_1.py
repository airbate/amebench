import numpy as np


def _silu(values):
    values = np.asarray(values, dtype=np.float32)
    exp_neg_abs = np.exp(-np.abs(values))
    denominator = np.float32(1.0) + exp_neg_abs
    sigmoid = np.where(
        values >= np.float32(0.0),
        np.float32(1.0) / denominator,
        exp_neg_abs / denominator,
    )
    return values * sigmoid


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("mlp_gate_up_silu expects exactly three inputs")

    x = np.asarray(inputs[0], dtype=np.float32)
    gate = np.asarray(inputs[1], dtype=np.float32)
    up = np.asarray(inputs[2], dtype=np.float32)

    gate_projection = np.matmul(x, gate)
    up_projection = np.matmul(x, up)

    result = _silu(gate_projection) * up_projection
    return np.asarray(result, dtype=np.float32)
