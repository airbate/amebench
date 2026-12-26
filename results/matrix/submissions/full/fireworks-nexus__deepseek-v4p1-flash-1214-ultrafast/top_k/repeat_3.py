import numpy as np

def kernel(*inputs):
    x = np.asarray(inputs[0], dtype=np.float32)
    k = 3
    sorted_x = np.sort(x, axis=-1)
    result = sorted_x[..., ::-1][..., :k]
    return np.array(result, dtype=np.float32, copy=True, order="C")
