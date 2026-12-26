#include "amebench_abi.h"

#include <math.h>
#include <stdlib.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *x = (const float *)inputs[0].data;
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t m_dim = inputs[0].shape[0];
    const uint64_t k_dim = inputs[0].shape[1];
    const uint64_t h_dim = inputs[1].shape[1];

    if (m_dim == 0) {
        return;
    }

    if (h_dim == 0) {
        for (uint64_t i = 0; i < m_dim * k_dim; ++i) {
            out[i] = 0.0f;
        }
        return;
    }

    float *hidden = (float *)malloc((size_t)h_dim * sizeof(float));
    if (hidden == NULL) {
        return;
    }

    for (uint64_t m = 0; m < m_dim; ++m) {
        const float *x_row = x + m * k_dim;

        for (uint64_t h = 0; h < h_dim; ++h) {
            float gate_sum = 0.0f;
            float up_sum = 0.0f;

            for (uint64_t k = 0; k < k_dim; ++k) {
                const float xv = x_row[k];
                gate_sum += xv * gate[k * h_dim + h];
                up_sum += xv * up[k * h_dim + h];
            }

            float silu;
            if (gate_sum >= 0.0f) {
                silu = gate_sum / (1.0f + expf(-gate_sum));
            } else {
                const float e = expf(gate_sum);
                silu = (gate_sum * e) / (1.0f + e);
            }
            hidden[h] = silu * up_sum;
        }

        float *out_row = out + m * k_dim;
        for (uint64_t n = 0; n < k_dim; ++n) {
            out_row[n] = 0.0f;
        }

        for (uint64_t h = 0; h < h_dim; ++h) {
            const float hv = hidden[h];
            const float *down_row = down + h * k_dim;
            for (uint64_t n = 0; n < k_dim; ++n) {
                out_row[n] += hv * down_row[n];
            }
        }
    }

    free(hidden);
}
