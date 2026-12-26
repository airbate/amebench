import numpy as np


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("kernel expects x, weights, and group_offsets")

    x, weights, group_offsets = inputs

    x = np.asarray(x)
    weights = np.asarray(weights)
    offsets = np.asarray(group_offsets)

    if x.ndim != 2:
        raise ValueError("x must be a 2-D array")
    if weights.ndim != 3:
        raise ValueError("weights must be a 3-D array")
    if offsets.ndim != 1:
        raise ValueError("group_offsets must be a 1-D array")

    num_rows, in_features = x.shape
    num_experts, weight_in_features, out_features = weights.shape

    if weight_in_features != in_features:
        raise ValueError("x and weights feature dimensions do not match")
    if offsets.shape[0] != num_experts + 1:
        raise ValueError("group_offsets must contain num_experts + 1 entries")

    acc_dtype = np.result_type(x.dtype, weights.dtype, np.float32)
    out = np.zeros((num_rows, out_features), dtype=np.float32)

    for expert in range(num_experts):
        start = int(offsets[expert])
        end = int(offsets[expert + 1])

        if start < 0 or end < start or end > num_rows:
            raise ValueError("group_offsets must be non-decreasing and within range")

        if start == end:
            continue

        x_group = np.asarray(x[start:end], dtype=acc_dtype)
        w_group = np.asarray(weights[expert], dtype=acc_dtype)
        out[start:end] = np.matmul(x_group, w_group)

    return out
