import numpy as np


def kernel(x, gate, up, down):
    values = x.astype(np.float64)
    gate_values = values @ gate.astype(np.float64)
    up_values = values @ up.astype(np.float64)
    hidden = gate_values / (1.0 + np.exp(-np.clip(gate_values, -700.0, 700.0))) * up_values
    return (hidden @ down.astype(np.float64)).astype(np.float32)
