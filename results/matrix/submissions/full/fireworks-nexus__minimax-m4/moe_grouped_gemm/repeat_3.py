import numpy as np


def kernel(*inputs):
    if len(inputs) != 3:
        raise ValueError("kernel expects x, weights, and group_offsets")

    x, weights, group_offsets = inputs
    x = np.asarray(x)
    weights = np.asarray(weights)
    offsets = np.asarray(group_offsets).reshape(-1)

    if x.ndim != 2:
        raise ValueError("x must be a two-dimensional array")
    if weights.ndim != 3:
        raise ValueError("weights must be a three-dimensional array")

    num_rows, in_features = x.shape
    num_experts, weight_in_features, out_features = weights.shape

    if in_features != weight_in_features:
        raise ValueError("x and weights have incompatible feature dimensions")
    if offsets.size != num_experts + 1:
        raise ValueError("group_offsets must contain one more entry than experts")

    out = np.zeros((num_rows, out_features), dtype=np.float32)

    for expert in range(num_experts):
        start = int(offsets[expert])
        end = int(offsets[expert + 1])

        if start < 0 or end < start or end > num_rows:
            raise ValueError("group_offsets contains an invalid range")
        if start == end:
            continue

        lhs = np.asarray(x[start:end], dtype=np.float64)
        rhs = np.asarray(weights[expert], dtype=np.float64)
        out[start:end] = np.matmul(lhs, rhs).astype(np.float32)

    return out
