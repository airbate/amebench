import numpy as np


def kernel(*inputs):
    x, weights, group_offsets = inputs

    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    offsets = np.asarray(group_offsets, dtype=np.int64)

    num_rows = x_arr.shape[0]
    out_features = w_arr.shape[2]
    num_groups = w_arr.shape[0]

    out = np.zeros((num_rows, out_features), dtype=np.float32)

    for group in range(num_groups):
        start = int(offsets[group])
        end = int(offsets[group + 1])
        if end > start:
            result = np.matmul(x_arr[start:end], w_arr[group])
            out[start:end] = result.astype(np.float32)

    return out
