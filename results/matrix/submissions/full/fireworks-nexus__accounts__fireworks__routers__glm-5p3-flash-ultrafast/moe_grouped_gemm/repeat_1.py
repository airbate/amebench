import numpy as np


def kernel(x, weights, group_offsets):
    x = np.asarray(x)
    weights = np.asarray(weights)
    group_offsets = np.asarray(group_offsets)

    if x.ndim != 2:
        raise ValueError("x must be a 2-D array")
    if weights.ndim != 3:
        raise ValueError("weights must be a 3-D array")

    M, K = x.shape
    E, Kw, N = weights.shape
    if Kw != K:
        raise ValueError("inner dimensions of x and weights do not match")
    if group_offsets.ndim != 1 or group_offsets.shape[0] != E + 1:
        raise ValueError("group_offsets must be a 1-D array of length E+1")

    # bfloat16 payloads arrive as RNE-quantized values in float32 containers.
    # Accumulate in float64 for maximum accuracy, then round once to float32.
    xf = x.astype(np.float64)
    wf = weights.astype(np.float64)
    offs = group_offsets.astype(np.int64)

    out = np.zeros((M, N), dtype=np.float64)

    for e in range(E):
        start = int(offs[e])
        end = int(offs[e + 1])
        if start < 0:
            start = 0
        if end > M:
            end = M
        if end <= start:
            continue
        # Rows assigned to expert e: out[start:end] = x[start:end] @ weights[e]
        out[start:end, :] = xf[start:end, :] @ wf[e]

    return out.astype(np.float32)
