import numpy as np


def _bf16_rne_to_f32(x):
    """Round float32 values to nearest bfloat16 (round-to-nearest-even),
    returned in a float32 container (the standard bf16 storage convention)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    # Round-to-nearest-even on the truncated low 16 bits.
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    # Keep NaNs intact (the integer add can wrap a NaN payload).
    nan_mask = np.isnan(x)
    if nan_mask.any():
        out = np.where(nan_mask, x, out).astype(np.float32)
    return out


def kernel(table, indices):
    table = np.asarray(table)
    indices = np.asarray(indices)

    if table.ndim < 1:
        raise ValueError("embedding table must be at least 1-D")
    if indices.dtype != np.int32:
        indices = indices.astype(np.int32)

    n_rows = table.shape[0]
    flat = indices.reshape(-1)

    # Token indices must be in-bounds (non-negative, < num_rows).
    if flat.size and (int(flat.min()) < 0 or int(flat.max()) >= n_rows):
        raise IndexError(
            "indices out of bounds for embedding table of size %d" % n_rows
        )

    # Fancy indexing / take always produces a new array (never a view).
    gathered = table.take(flat, axis=0)

    # General path: output shape is indices.shape + table.shape[1:].
    out_shape = tuple(indices.shape) + tuple(table.shape[1:])
    out = gathered.reshape(out_shape)

    # Values are already bf16-quantized, so RNE is exact here, but apply it
    # anyway so the general path always returns valid bf16-representable data.
    return _bf16_rne_to_f32(out)
