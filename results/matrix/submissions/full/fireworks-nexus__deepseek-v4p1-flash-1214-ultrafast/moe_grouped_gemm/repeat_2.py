import numpy as np


def kernel(*inputs):
    x, weights, group_offsets = inputs

    x_f32 = np.asarray(x, dtype=np.float32)
    weights_f32 = np.asarray(weights, dtype=np.float32)
    offsets = np.asarray(group_offsets)

    num_experts = weights_f32.shape[0]
    out = np.zeros((x_f32.shape[0], weights_f32.shape[2]), dtype=np.float32)

    for expert in range(num_experts):
        start = int(offsets[expert])
        end = int(offsets[expert + 1])
        if end > start:
            out[start:end] = np.matmul(
                x_f32[start:end],
                weights_f32[expert],
            )

    return out
