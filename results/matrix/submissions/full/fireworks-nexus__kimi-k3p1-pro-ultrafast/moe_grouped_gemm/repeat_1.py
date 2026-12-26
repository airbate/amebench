import numpy as np


def kernel(x, weights, group_offsets):
    x = np.asarray(x, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    group_offsets = np.asarray(group_offsets)

    out = np.zeros((x.shape[0], weights.shape[2]), dtype=np.float32)
    for expert in range(weights.shape[0]):
        start = int(group_offsets[expert])
        end = int(group_offsets[expert + 1])
        if end > start:
            out[start:end] = np.matmul(x[start:end], weights[expert])

    return out
