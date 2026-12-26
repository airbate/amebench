import numpy as np

def kernel(*inputs):
    x, weight = inputs
    x_arr = np.asarray(x)
    w_arr = np.asarray(weight)

    x64 = x_arr.astype(np.float64, copy=False)
    w64 = w_arr.astype(np.float64, copy=False)

    mean_square = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_square + 1.0e-6)
    result = (x64 * inv_rms) * w64

    return np.array(result, dtype=np.float32, copy=True)
