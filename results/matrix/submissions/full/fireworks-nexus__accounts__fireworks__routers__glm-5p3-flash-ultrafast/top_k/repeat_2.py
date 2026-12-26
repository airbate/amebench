import numpy as np


def kernel(x, k=3):
    x = np.asarray(x)
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    k = int(k)
    # Sort along the last dimension, then take the k largest in descending order.
    sorted_desc = np.sort(x, axis=-1)[..., ::-1]
    values = sorted_desc[..., :k]
    # Ensure a contiguous, freshly-owned float32 array (not a view of the input).
    values = np.ascontiguousarray(values, dtype=np.float32)
    return values
