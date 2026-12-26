import numpy as np


def kernel(*inputs):
    x, weights, group_offsets = inputs

    x = np.asarray(x)
    weights = np.asarray(weights)
    group_offsets = np.asarray(group_offsets)

    num_rows = x.shape[0]
    num_groups = weights.shape[0]
    out_cols = weights.shape[2]

    out = np.zeros((num_rows, out_cols), dtype=np.float32)

    for g in range(num_groups):
        start = int(group_offsets[g])
        end = int(group_offsets[g + 1])
        if end <= start:
            continue

        x_group = x[start:end].astype(np.float64, copy=False)
        w_group = weights[g].astype(np.float64, copy=False)
        out[start:end] = np.matmul(x_group, w_group).astype(np.float32)

    return out
