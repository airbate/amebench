#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void norm_rope(const float *src,
                      const float *weight,
                      const float *cos_table,
                      const float *sin_table,
                      const int32_t *positions,
                      float *dst,
                      size_t batch,
                      size_t seq,
                      size_t heads,
                      size_t head_dim)
{
    const size_t half = head_dim / 2;
    const float eps = 1.0e-6f;

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            const size_t position = (size_t)positions[b * seq + s];
            const float *cos_row = cos_table + position * half;
            const float *sin_row = sin_table + position * half;

            for (size_t h = 0; h < heads; ++h) {
                const size_t base = ((b * seq + s) * heads + h) * head_dim;
                const float *x = src + base;
                float *out = dst + base;

                float sum_sq = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    const float v = x[d];
                    sum_sq += v * v;
                }

                const float mean_sq = sum_sq / (float)head_dim;
                const float inv_rms = 1.0f / sqrtf(mean_sq + eps);

                for (size_t i = 0; i < half; ++i) {
                    const size_t j = i + half;
                    const float x0 = x[i] * inv_rms * weight[i];
                    const float x1 = x[j] * inv_rms * weight[j];
                    const float c = cos_row[i];
                    const float sn = sin_row[i];

                    out[i] = x0 * c - x1 * sn;
                    out[j] = x1 * c + x0 * sn;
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
    const AmebenchTensor *cos_table = &inputs[4];
    const AmebenchTensor *sin_table = &inputs[5];
    const AmebenchTensor *positions = &inputs[6];

    const size_t batch = (size_t)q->shape[0];
    const size_t seq = (size_t)q->shape[1];
    const size_t q_heads = (size_t)q->shape[2];
    const size_t head_dim = (size_t)q->shape[3];
    const size_t k_heads = (size_t)k->shape[2];

    norm_rope((const float *)q->data,
              (const float *)q_weight->data,
              (const float *)cos_table->data,
              (const float *)sin_table->data,
              (const int32_t *)positions->data,
              (float *)outputs[0].data,
              batch, seq, q_heads, head_dim);

    norm_rope((const float *)k->data,
              (const float *)k_weight->data,
              (const float *)cos_table->data,
              (const float *)sin_table->data,
              (const int32_t *)positions->data,
              (float *)outputs[1].data,
              batch, seq, k_heads, head_dim);
}
