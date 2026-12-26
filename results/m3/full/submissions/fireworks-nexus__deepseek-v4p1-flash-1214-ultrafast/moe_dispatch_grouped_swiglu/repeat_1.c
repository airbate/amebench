#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>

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
    const size_t I = (size_t)inputs[3].shape[2];

    for (size_t t = 0; t < T; ++t) {
        for (size_t d = 0; d < D; ++d) {
            out[t * D + d] = x[t * D + d];
        }
    }

    if (T == 0 || D == 0 || K == 0 || I == 0 || E == 0) {
        return;
    }

    float *h = (float *)malloc(I * sizeof(float));
    if (h == NULL) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const float *x_t = x + t * D;
        float *out_t = out + t * D;

        for (size_t k = 0; k < K; ++k) {
            const int32_t e_raw = expert_indices[t * K + k];
            if (e_raw < 0 || (uint64_t)e_raw >= (uint64_t)E) {
                continue;
            }

            const size_t e = (size_t)e_raw;
            const float w = expert_weights[t * K + k];

            const float *gate_e = gate + e * D * I;
            const float *up_e = up + e * D * I;
            const float *down_e = down + e * I * D;

            for (size_t j = 0; j < I; ++j) {
                float g = 0.0f;
                float u = 0.0f;

                for (size_t d = 0; d < D; ++d) {
                    const float xv = x_t[d];
                    g += xv * gate_e[d * I + j];
                    u += xv * up_e[d * I + j];
                }

                const float sig = 1.0f / (1.0f + expf(-g));
                h[j] = (g * sig) * u;
            }

            for (size_t d = 0; d < D; ++d) {
                float y = 0.0f;
                for (size_t j = 0; j < I; ++j) {
                    y += h[j] * down_e[j * D + d];
                }
                out_t[d] += w * y;
            }
        }
    }

    free(h);
}
