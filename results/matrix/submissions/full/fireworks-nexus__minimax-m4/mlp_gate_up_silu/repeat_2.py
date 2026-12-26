import numpy as np


def _silu_inplace(z):
    e = np.abs(z)
    np.negative(e, out=e)
    np.exp(e, out=e)
    d = e + np.float32(1.0)
    np.divide(e, d, out=e)
    np.reciprocal(d, out=d)
    np.copyto(d, e, where=z < 0)
    z *= d
    return z


def kernel(*inputs):
    x, gate, up = inputs
    xf = np.asarray(x, dtype=np.float32)
    gf = np.asarray(gate, dtype=np.float32)
    uf = np.asarray(up, dtype=np.float32)

    if xf.ndim == 2 and gf.ndim == 2 and uf.ndim == 2:
        g = np.dot(xf, gf)
        u = np.dot(xf, uf)
    else:
        g = np.matmul(xf, gf)
        u = np.matmul(xf, uf)

    _silu_inplace(g)
    g *= u
    return g
