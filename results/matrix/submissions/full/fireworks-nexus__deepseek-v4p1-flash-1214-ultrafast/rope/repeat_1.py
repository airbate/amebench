import numpy as np


def _table_broadcast_shape(table, x_shape, half):
    x_prefix = x_shape[:-1]
    t_prefix = table.shape[:-1]
    n_x = len(x_prefix)
    n_t = len(t_prefix)

    if n_t == 0:
        return (1,) * n_x + (half,)

    candidates = []
    if n_t <= n_x:
        for start in range(n_x - n_t + 1):
            ok = True
            for i in range(n_t):
                td = t_prefix[i]
                xd = x_prefix[start + i]
                if td != 1 and td != xd:
                    ok = False
                    break
            if ok:
                candidates.append(start)

    if len(candidates) == 1:
        start = candidates[0]
    elif len(x_shape) == 4 and n_t == 1:
        start = 1
    elif len(x_shape) == 3 and n_t == 1:
        if x_prefix[1] == t_prefix[0]:
            start = 1
        elif x_prefix[0] == t_prefix[0]:
            start = 0
        else:
            start = n_x - n_t
    else:
        start = n_x - n_t

    shape = [1] * n_x + [half]
    for i, d in enumerate(t_prefix):
        shape[start + i] = d
    return tuple(shape)


def kernel(*inputs):
    x, cos, sin = inputs

    x = np.asarray(x, dtype=np.float32)
    cos = np.asarray(cos, dtype=np.float32)
    sin = np.asarray(sin, dtype=np.float32)

    if x.ndim < 1 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have an even last dimension")

    half = x.shape[-1] // 2

    if cos.shape[-1] != half or sin.shape[-1] != half:
        raise ValueError("cos and sin last dimensions must equal half of x's last dimension")

    cos_shape = _table_broadcast_shape(cos, x.shape, half)
    sin_shape = _table_broadcast_shape(sin, x.shape, half)

    cos_b = cos.reshape(cos_shape)
    sin_b = sin.reshape(sin_shape)

    x1 = x[..., :half]
    x2 = x[..., half:]

    out = np.empty(x.shape, dtype=np.float32)
    out[..., :half] = x1 * cos_b - x2 * sin_b
    out[..., half:] = x2 * cos_b + x1 * sin_b

    return out
