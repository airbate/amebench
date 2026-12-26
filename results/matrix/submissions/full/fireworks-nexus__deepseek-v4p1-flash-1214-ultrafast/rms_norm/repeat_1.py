import numpy as np

def kernel(x, weight):
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + 1.0e-6)
    out = x64 * inv_rms * w64
    return np.asarray(out, dtype=np.float32)
