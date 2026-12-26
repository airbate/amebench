import numpy as np

def kernel(x):
    x = np.asarray(x)
    # Compute in double precision for accuracy, then cast to the declared float32 output.
    xf = x.astype(np.float64, copy=True)

    # Numerically stable sigmoid: exp(-|x|) is in (0, 1], so no overflow for any input.
    # For x >= 0: sigmoid(x) = 1 / (1 + exp(-x))
    # For x <  0: sigmoid(x) = exp(x) / (1 + exp(x))
    t = np.exp(-np.abs(xf))
    neg = xf < 0.0
    sig = np.where(neg, t / (1.0 + t), 1.0 / (1.0 + t))

    out = xf * sig
    return out.astype(np.float32)
