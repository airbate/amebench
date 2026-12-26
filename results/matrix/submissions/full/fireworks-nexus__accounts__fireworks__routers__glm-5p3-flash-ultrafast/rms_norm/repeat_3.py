import numpy as np

_EPS = 1.0e-06


def kernel(*inputs):
    x = np.asarray(inputs[0])
    weight = np.asarray(inputs[1]) if len(inputs) > 1 else None

    # Accumulate in float64 for numerical robustness (covers bfloat16-in-float32
    # containers as well as plain float32 inputs).
    xf = x.astype(np.float64, copy=True)

    if xf.ndim == 0:
        xf = xf.reshape(1)

    # Root-mean-square over the last dimension.
    sq = xf * xf
    ms = np.mean(sq, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + _EPS)

    y = xf * inv_rms

    if weight is not None:
        wf = weight.astype(np.float64, copy=True).reshape(-1)
        if wf.shape[0] != y.shape[-1]:
            raise ValueError(
                "weight size (%d) does not match last dimension of x (%d)"
                % (wf.shape[0], y.shape[-1])
            )
        y = y * wf

    # Return a fresh array with the declared dtype (float32, RNE on downcast).
    return y.astype(np.float32)
