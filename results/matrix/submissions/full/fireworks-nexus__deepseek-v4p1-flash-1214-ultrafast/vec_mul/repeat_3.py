import numpy as np

def kernel(*inputs):
    a, b = inputs
    out = np.multiply(
        np.asarray(a, dtype=np.float32),
        np.asarray(b, dtype=np.float32),
        dtype=np.float32,
    )

    bits = out.view(np.uint32)
    special = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    bits[...] = np.where(special, bits, rounded)

    return out
