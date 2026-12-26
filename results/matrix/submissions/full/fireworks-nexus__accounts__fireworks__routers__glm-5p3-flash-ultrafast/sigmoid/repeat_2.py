import numpy as np


def kernel(x):
    x = np.asarray(x)

    # Work in a higher-precision accumulator (float64) for the transcendental
    # evaluation, then cast down to the declared output dtype (float32).
    xf = x.astype(np.float64, copy=True)

    # Numerically stable formulation:
    #   sigmoid(t) = 1 / (1 + exp(-t))          for t >= 0
    #   sigmoid(t) = exp(t) / (1 + exp(t))      for t < 0
    # Both branches are expressible via e = exp(-|t|), which lies in (0, 1]
    # and therefore never overflows, even for very large |t|.
    e = np.exp(-np.abs(xf))
    pos = xf >= 0
    out = np.where(pos, 1.0 / (1.0 + e), e / (1.0 + e))

    # Handle infinities exactly (sigmoid(-inf) = 0, sigmoid(+inf) = 1);
    # the formulation above already yields these, but guard against any
    # residual NaN from inf - inf style issues (there are none here, so
    # this is a no-op for finite and infinite inputs alike).
    out = np.where(np.isnan(out) & ~np.isnan(xf), 0.5 * np.sign(xf) + 0.5, out)

    # Return a brand-new array with the declared dtype; never a view of x.
    return np.ascontiguousarray(out, dtype=np.float32)
