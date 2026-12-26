import numpy as np


def kernel(a, b):
    result = np.asarray(a * b, dtype=np.float32)
    bits = result.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)
