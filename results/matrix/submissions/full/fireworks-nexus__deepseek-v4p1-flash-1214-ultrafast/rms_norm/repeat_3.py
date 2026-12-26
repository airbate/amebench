import numpy as np

def kernel(*inputs):
    x, weight = inputs
    x_f = np.asarray(x, dtype=np.float64)
    w_f = np.asarray(weight, dtype=np.float64)

    mean_square = np.mean(x_f * x_f, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_square + 1.0e-6)
    out = (x_f * inv_rms) * w_f

    return np.asarray(out, dtype=np.float32)
