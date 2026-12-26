import numpy as np


def kernel(*inputs):
    """Grouped GEMM over packed variable-length expert groups.

    x             : [total_rows, hidden]        bfloat16 values in float32
    weights       : [num_experts, hidden, out]  bfloat16 values in float32
    group_offsets : [num_experts + 1]           cumulative row boundaries

    Returns a new float32 array of shape [total_rows, out].
    """
    if len(inputs) != 3:
        raise TypeError("moe_grouped_gemm expects exactly three inputs")

    x, weights, group_offsets = inputs

    x = np.asarray(x, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    offsets = np.asarray(group_offsets)

    if x.ndim != 2:
        raise ValueError("x must be a 2-D array")
    if weights.ndim != 3:
        raise ValueError("weights must be a 3-D array")
    if offsets.ndim != 1:
        raise ValueError("group_offsets must be a 1-D array")

    n_rows, hidden = x.shape
    n_experts, w_hidden, n_out = weights.shape

    if w_hidden != hidden:
        raise ValueError("x and weights disagree on the reduction dimension")
    if offsets.shape[0] != n_experts + 1:
        raise ValueError("group_offsets must have num_experts + 1 entries")
    if not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError("group_offsets must be an integer array")

    off = offsets.astype(np.int64, copy=False)
    if np.any(off[1:] < off[:-1]):
        raise ValueError("group_offsets must be non-decreasing")
    if np.any(off < 0) or np.any(off > n_rows):
        raise ValueError("group_offsets entries must lie within [0, n_rows]")

    out = np.zeros((n_rows, n_out), dtype=np.float32)

    if n_out == 0 or hidden == 0:
        return out

    for e in range(n_experts):
        start = int(off[e])
        end = int(off[e + 1])
        if end > start:
            np.matmul(x[start:end], weights[e], out=out[start:end])

    return out
