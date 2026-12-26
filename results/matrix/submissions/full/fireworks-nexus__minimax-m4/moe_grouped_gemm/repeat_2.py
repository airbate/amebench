import numpy as np


def kernel(*inputs):
    """Grouped GEMM over packed variable-length expert groups.

    ``x`` holds rows packed back-to-back; ``group_offsets`` gives the
    half-open row boundaries of each group, and group ``g`` is multiplied by
    the weight matrix ``weights[g]``.
    """
    if len(inputs) != 3:
        raise ValueError(
            "moe_grouped_gemm expects 3 inputs: x, weights, group_offsets"
        )

    x_in, w_in, off_in = inputs

    x = np.asarray(x_in, dtype=np.float32)
    w = np.asarray(w_in, dtype=np.float32)
    off = np.asarray(off_in)

    if x.ndim != 2:
        raise ValueError("x must be a 2-D array")
    if w.ndim != 3:
        raise ValueError("weights must be a 3-D array")
    if off.ndim != 1:
        raise ValueError("group_offsets must be a 1-D array")

    n_rows, n_in = x.shape
    n_groups, w_in_dim, n_out = w.shape

    if w_in_dim != n_in:
        raise ValueError("x and weights disagree on the reduction dimension")
    if off.shape[0] != n_groups + 1:
        raise ValueError(
            "group_offsets must have exactly one more entry than there are groups"
        )

    out = np.zeros((n_rows, n_out), dtype=np.float32)

    off = off.astype(np.int64, copy=False)
    for g in range(n_groups):
        start = int(off[g])
        stop = int(off[g + 1])
        if start < 0 or stop > n_rows or start > stop:
            raise ValueError("group_offsets are out of range or not non-decreasing")
        if start == stop:
            continue
        out[start:stop] = x[start:stop] @ w[g]

    return out
