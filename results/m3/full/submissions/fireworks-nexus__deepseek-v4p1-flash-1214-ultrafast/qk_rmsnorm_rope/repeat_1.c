#include "amebench_abi.h"
#include <math.h>
#include <stddef.h>

static void process_tensor(const float *x,
                           const float *weight,
                           const float *cos_tab,
                           const float *sin_tab,
                           const int32_t *positions,
                           float *out,
                           size_t B,
                           size_t S,
                           size_t H,
                           size_t D)
{
    const size_t half = D / 2;
    const float eps = 1.0e-6f;

    for (size_t b = 0; b < B; ++b) {
        for (size_t s = 0; s < S; ++s) {
            const int32_t pos = positions[b * S + s];
            const size_t pos_offset = (size_t)pos * half;
            const float *cos_row = cos_tab + pos_offset;
            const float *sin_row = sin_tab + pos_offset;

            for (size_t h = 0; h < H; ++h) {
                const size_t base = ((b * S + s) * H + h) * D;

                float sum_sq = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    const float v = x[base + d];
                    sum_sq += v * v;
                }

                const float mean_sq = sum_sq / (float)D;
                const float inv_rms = 1.0f / sqrtf(mean_sq + eps);

                for (size_t i = 0; i < half; ++i) {
                    const float x1 = x[base + i] * inv_rms * weight[i];
                    const float x2 = x[base + i + half] * inv_rms * weight[i + half];
                    const float c = cos_row[i];
                    const float sn = sin_row[i];

                    out[base + i] = x1 * c - x2 * sn;
                    out[base + i + half] = x2 * c + x1 * sn;
                }
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *q_weight = (const float *)inputs[2].data;
    const float *k_weight = (const float *)inputs[3].data;
    const float *cos_tab = (const float *)inputs[4].data;
    const float *sin_tab = (const float *)inputs[5].data;
    const int32_t *positions = (const int32_t *)inputs[6].data;

    float *q_out = (float *)outputs[0].data;
    float *k_out = (float *)outputs[1].data;

    const size_t B = (size_t)inputs[0].shape[0];
    const size_t S = (size_t)inputs[0].shape[1];
    const size_t Hq = (size_t)inputs[0].shape[2];
    const size_t D = (size_t)inputs[0].shape[3];
    const size_t Hk = (size_t)inputs[1].shape[2];

    process_tensor(q, q_weight, cos_tab, sin_tab, positions, q_out, B, S, Hq, D);
    process_tensor(k, k_weight, cos_tab, sin_tab, positions, k_out, B, S, Hk, D);
}
