#include <math.h>
#include "amebench_abi.h"

static void amebench_process_qk(
    const AmebenchTensor *in,
    const AmebenchTensor *weight,
    const AmebenchTensor *cos_t,
    const AmebenchTensor *sin_t,
    const AmebenchTensor *positions,
    AmebenchTensor *out)
{
    const uint64_t B = in->shape[0];
    const uint64_t S = in->shape[1];
    const uint64_t H = in->shape[2];
    const uint64_t D = in->shape[3];
    const uint64_t half = D / 2;

    const float *x = (const float *)in->data;
    const float *w = (const float *)weight->data;
    const float *cos_data = (const float *)cos_t->data;
    const float *sin_data = (const float *)sin_t->data;
    const int32_t *pos_data = (const int32_t *)positions->data;
    float *y = (float *)out->data;

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t s = 0; s < S; ++s) {
            const uint64_t bs = b * S + s;
            const int32_t pos = pos_data[bs];
            const uint64_t rope_base = (uint64_t)pos * half;

            for (uint64_t h = 0; h < H; ++h) {
                const uint64_t base = (bs * H + h) * D;

                float sum_sq = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    const float v = x[base + d];
                    sum_sq += v * v;
                }

                const float mean_sq = sum_sq / (float)D;
                const float inv_rms = 1.0f / sqrtf(mean_sq + 1.0e-6f);

                for (uint64_t i = 0; i < half; ++i) {
                    const float x0 = x[base + i];
                    const float x1 = x[base + i + half];

                    const float n0 = (x0 * inv_rms) * w[i];
                    const float n1 = (x1 * inv_rms) * w[i + half];

                    const float c = cos_data[rope_base + i];
                    const float sn = sin_data[rope_base + i];

                    y[base + i] = n0 * c - n1 * sn;
                    y[base + i + half] = n1 * c + n0 * sn;
                }
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q = &inputs[0];
    const AmebenchTensor *k = &inputs[1];
    const AmebenchTensor *q_weight = &inputs[2];
    const AmebenchTensor *k_weight = &inputs[3];
    const AmebenchTensor *cos_t = &inputs[4];
    const AmebenchTensor *sin_t = &inputs[5];
    const AmebenchTensor *positions = &inputs[6];

    AmebenchTensor *q_out = &outputs[0];
    AmebenchTensor *k_out = &outputs[1];

    amebench_process_qk(q, q_weight, cos_t, sin_t, positions, q_out);
    amebench_process_qk(k, k_weight, cos_t, sin_t, positions, k_out);
}
