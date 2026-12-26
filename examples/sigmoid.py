import numpy as np


def kernel(x):
    x64 = x.astype(np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(x64, -700.0, 700.0)))).astype(np.float32)
