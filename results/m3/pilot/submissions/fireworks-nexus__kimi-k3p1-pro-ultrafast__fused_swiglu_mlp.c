#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *x = (const float *)inputs[0].data;
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t m_size = inputs[0].shape[0];
    const uint64_t k_size = inputs[0].shape[1];
    const uint64_t h_size = inputs[1].shape[1];

    for (uint64_t m = 0; m < m_size; ++m) {
        float *out_row = out + m * k_size;
        const float *x_row = x + m * k_size;

        for (uint64_t n = 0; n < k_size; ++n) {
            out_row[n] = 0.0f;
        }

        for (uint64_t h = 0; h < h_size; ++h) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;

            for (uint64_t k = 0; k < k_size; ++k) {
                const float xv = x_row[k];
                gate_acc += xv * gate[k * h_size + h];
                up_acc += xv * up[k * h_size + h];
            }

            const float silu = gate_acc / (1.0f + expf(-gate_acc));
            const float hidden = silu * up_acc;
            const float *down_row = down + h * k_size;

            for (uint64_t n = 0; n < k_size; ++n) {
                out_row[n] += hidden * down_row[n];
            }
        }
    }
}
