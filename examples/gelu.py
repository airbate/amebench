import math
import numpy as np


def kernel(x):
    values = x.astype(np.float64)
    erf = np.fromiter((math.erf(float(value) / math.sqrt(2.0)) for value in values.flat), dtype=np.float64, count=values.size).reshape(values.shape)
    return (0.5 * values * (1.0 + erf)).astype(np.float32)
