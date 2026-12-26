import numpy as np


def kernel(x, expert_indices, expert_weights, gate, up, down):
    values = x.astype(np.float64)
    result = np.zeros_like(values, dtype=np.float64)
    for token in range(values.shape[0]):
        for route in range(expert_indices.shape[1]):
            expert = int(expert_indices[token, route])
            gate_values = values[token] @ gate[expert].astype(np.float64)
            up_values = values[token] @ up[expert].astype(np.float64)
            hidden = gate_values / (1.0 + np.exp(-np.clip(gate_values, -700.0, 700.0))) * up_values
            result[token] += expert_weights[token, route] * (hidden @ down[expert].astype(np.float64))
    return result.astype(np.float32)
