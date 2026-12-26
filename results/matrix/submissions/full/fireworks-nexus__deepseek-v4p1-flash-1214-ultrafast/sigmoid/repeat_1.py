import numpy as np


def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    out = np.empty(x.shape, dtype=np.float32)

    positive = x >= 0
    negative = ~positive

    if np.any(positive):
        xp = x[positive]
        out[positive] = np.float32(1.0) / (np.float32(1.0) + np.exp(-xp))

    if np.any(negative):
        xn = x[negative]
        exp_xn = np.exp(xn)
        out[negative] = exp_xn / (np.float32(1.0) + exp_xn)

    return out
