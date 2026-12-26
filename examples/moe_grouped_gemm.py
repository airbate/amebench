import numpy as np


def kernel(x, weights, group_offsets):
    values = x.astype(np.float64)
    result = np.empty((x.shape[0], weights.shape[-1]), dtype=np.float64)
    for group in range(weights.shape[0]):
        start, stop = int(group_offsets[group]), int(group_offsets[group + 1])
        result[start:stop] = values[start:stop] @ weights[group].astype(np.float64)
    return result.astype(np.float32)
