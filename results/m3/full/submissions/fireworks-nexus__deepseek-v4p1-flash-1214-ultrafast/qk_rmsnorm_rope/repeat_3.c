#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

static void rmsnorm_rope_process(
    const float *in,
    float *out,
    const float *weight,
    const float *cos_table,
    const float *sin_table,
    const int32_t *positions,
    uint64_t batch,
    uint64_t seq,
    uint64_t heads,
    uint64_t head_dim)
{
    const uint64_t half = head_dim / 2;
    const float eps = 1.0e-6f;

    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t s = 0; s < seq; ++s) {
            const int32_t pos = positions[b * seq + s];
            const float *cos_row = cos_table + (uint64_t)pos * half;
            const float *sin_row = sin_table + (uint64_t)pos * half;

            for (uint64_t h = 0; h < heads; ++h) {
                const uint64_t base = ((b * seq + s) * heads + h) * head_dim;

                float sum_sq = 0.0f;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    const float v = in[base + d];
                    sum_sq += v * v;
                }

                const float mean_sq = sum_sq / (float)head_dim;
                const float inv_rms = 1.0f / sqrtf(mean_sq + eps);

                for (uint64_t i = 0; i < half; ++i) {
                    const float x0 = in[base + i];
                    const float x1 = in[base + i + half];

                    const float n0 = (x0 * inv_rms) * weight[i];
                    const float n1 = (x1 * inv_rms) * weight[i + half];

                    const float c = cos_row[i];
                    const float sn = sin_row[i];

                    out[base + i] = n0 * c - n1 * sn;
                    out[base + i + half] = n1 * c + n0 * sn;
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
    const float *cos_table = (const float *)inputs[4].data;
    const float *sin_table = (const float *)inputs[5].data;
    const int32_t *positions = (const int32_t *)inputs[6].data;

    float *q_out = (float *)outputs[0].data;
    float *k_out = (float *)outputs[1].data;

    const uint64_t batch = inputs[0].shape[0];
    const uint64_t seq = inputs[0].shape[1];
    const uint64_t q_heads = inputs[0].shape[2];
    const uint64_t head_dim = inputs[0].shape[3];
    const uint64_t k_heads = inputs[1].shape[2];

    rmsnorm_rope_process(
        q, q_out, q_weight, cos_table, sin_table, positions,
        batch, seq, q_heads, head_dim);

    rmsnorm_rope_process(
        k, k_out, k_weight, cos_table, sin_table, positions,
        batch, seq, k_heads, head_dim);
}
