#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const int32_t *expert_indices = (const int32_t *)inputs[1].data;
    const float *expert_weights = (const float *)inputs[2].data;
    const float *gate = (const float *)inputs[3].data;
    const float *up = (const float *)inputs[4].data;
    const float *down = (const float *)inputs[5].data;
    float *out = (float *)outputs[0].data;

    const uint64_t T = inputs[0].shape[0];
    const uint64_t D = inputs[0].shape[1];
    const uint64_t K = inputs[1].shape[1];
    const uint64_t E = inputs[3].shape[0];
    const uint64_t H = inputs[3].shape[2];

    for (uint64_t t = 0; t < T; ++t) {
        for (uint64_t d = 0; d < D; ++d) {
            out[t * D + d] = x[t * D + d];
        }
    }

    if (T == 0 || D == 0 || K == 0 || H == 0) {
        return;
    }

    float *act = (float *)malloc((size_t)H * sizeof(float));
    if (act == NULL) {
        return;
    }

    for (uint64_t t = 0; t < T; ++t) {
        const float *x_t = x + t * D;
        float *out_t = out + t * D;

        for (uint64_t k = 0; k < K; ++k) {
            const int32_t e_idx = expert_indices[t * K + k];
            if (e_idx < 0 || (uint64_t)e_idx >= E) {
                continue;
            }

            const uint64_t e = (uint64_t)e_idx;
            const float w = expert_weights[t * K + k];

            const float *gate_e = gate + e * D * H;
            const float *up_e = up + e * D * H;
            const float *down_e = down + e * H * D;

            for (uint64_t h = 0; h < H; ++h) {
                float g = 0.0f;
                float u = 0.0f;

                for (uint64_t d = 0; d < D; ++d) {
                    const float xv = x_t[d];
                    g += xv * gate_e[d * H + h];
                    u += xv * up_e[d * H + h];
                }

                act[h] = silu_f32(g) * u;
            }

            for (uint64_t d = 0; d < D; ++d) {
                float y = 0.0f;

                for (uint64_t h = 0; h < H; ++h) {
                    y += act[h] * down_e[h * D + d];
                }

                out_t[d] += w * y;
            }
        }
    }

    free(act);
}
