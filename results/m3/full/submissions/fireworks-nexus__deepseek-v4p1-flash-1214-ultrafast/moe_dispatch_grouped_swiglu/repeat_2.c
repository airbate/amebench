#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const int32_t *expert_indices = (const int32_t *)inputs[1].data;
    const float *expert_weights = (const float *)inputs[2].data;
    const float *gate = (const float *)inputs[3].data;
    const float *up = (const float *)inputs[4].data;
    const float *down = (const float *)inputs[5].data;
    float *out = (float *)outputs[0].data;

    const size_t T = (size_t)inputs[0].shape[0];
    const size_t D = (size_t)inputs[0].shape[1];
    const size_t K = (size_t)inputs[1].shape[1];
    const size_t E = (size_t)inputs[3].shape[0];
    const size_t H = (size_t)inputs[3].shape[2];

    const size_t out_count = T * D;
    for (size_t i = 0; i < out_count; ++i) {
        out[i] = 0.0f;
    }

    if (T == 0 || D == 0 || K == 0 || H == 0 || E == 0) {
        return;
    }

    float *gate_acc = (float *)malloc(H * sizeof(float));
    float *up_acc = (float *)malloc(H * sizeof(float));
    if (gate_acc == NULL || up_acc == NULL) {
        free(gate_acc);
        free(up_acc);
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const float *xt = x + t * D;

        for (size_t k = 0; k < K; ++k) {
            const int32_t e_raw = expert_indices[t * K + k];
            if (e_raw < 0 || (size_t)e_raw >= E) {
                continue;
            }

            const size_t e = (size_t)e_raw;
            const float route_weight = expert_weights[t * K + k];

            const float *gate_e = gate + e * D * H;
            const float *up_e = up + e * D * H;
            const float *down_e = down + e * H * D;

            for (size_t h = 0; h < H; ++h) {
                float g = 0.0f;
                float u = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    const float xv = xt[d];
                    g += xv * gate_e[d * H + h];
                    u += xv * up_e[d * H + h];
                }
                gate_acc[h] = g;
                up_acc[h] = u;
            }

            for (size_t h = 0; h < H; ++h) {
                const float g = gate_acc[h];
                const float sigmoid = 1.0f / (1.0f + expf(-g));
                gate_acc[h] = (g * sigmoid) * up_acc[h];
            }

            for (size_t d = 0; d < D; ++d) {
                float y = 0.0f;
                for (size_t h = 0; h < H; ++h) {
                    y += gate_acc[h] * down_e[h * D + d];
                }
                out[t * D + d] += route_weight * y;
            }
        }
    }

    free(gate_acc);
    free(up_acc);
}
