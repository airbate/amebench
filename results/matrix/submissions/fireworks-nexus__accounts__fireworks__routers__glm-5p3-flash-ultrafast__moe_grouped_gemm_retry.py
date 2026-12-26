import numpy as np


def kernel(x, weights, group_offsets):
    """
    MOE grouped GEMM.

    x             : (M, K) bfloat16 payloads stored in float32 containers
    weights       : (E, K, N) bfloat16 payloads stored in float32 containers
    group_offsets : (E + 1,) int32; rows [group_offsets[e], group_offsets[e+1])
                    of x belong to expert e

    out           : (M, N) float32, out[i, :] = x[i, :] @ weights[expert(i), :, :]

    Rows not covered by any group (if the offsets do not span all of [0, M))
    are left as zeros. Computation is done in float64 (exact for bf16-quantized
    inputs) and rounded once to float32 on store, so the result is the true
    mathematical product of the given quantized values.
    """
    x_arr = np.asarray(x)
    w_arr = np.asarray(weights)
    offs = np.asarray(group_offsets)

    # Promote bf16-quantized payloads to float64 for exact accumulation.
    # copy=True guarantees we never alias or mutate the caller's buffers.
    x64 = x_arr.astype(np.float64, copy=True)
    w64 = w_arr.astype(np.float64, copy=True)

    if x64.ndim != 2 or w64.ndim != 3:
        raise ValueError(
            "moe_grouped_gemm expects x:(M,K), weights:(E,K,N), "
            "group_offsets:(E+1,)"
        )

    M, K = x64.shape
    E, Kw, N = w64.shape
    if K != Kw:
        raise ValueError(
            "inner dimension mismatch: x has K=%d, weights have K=%d" % (K, Kw)
        )

    out64 = np.zeros((M, N), dtype=np.float64)

    num_groups = min(E, max(offs.shape[0] - 1, 0))
    for e in range(num_groups):
        start = int(offs[e])
        end = int(offs[e + 1])
        # Valid inputs are monotonic within [0, M]; clamp defensively so
        # degenerate offsets cannot crash or write out of bounds.
        start = min(max(start, 0), M)
        end = min(max(end, start), M)
        if end > start:
            # (rows_in_group, K) @ (K, N) -> (rows_in_group, N)
            out64[start:end, :] = x64[start:end, :] @ w64[e]

    # Single rounding step from the exact float64 result to the declared
    # float32 output dtype. New array, never a view of any input.
    return out64.astype(np.float32)
