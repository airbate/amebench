#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void qk_rmsnorm_rope_run(
    const float *x,
    float *y,
    const float *weight,
    const int32_t *positions,
    const float *cos_table,
    const float *sin_table,
    size_t batch,
    size_t seq,
    size_t heads,
    size_t dim,
    size_t cos_stride,
    size_t sin_stride)
{
    const size_t half = dim / 2;

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            const size_t token = b * seq + s;
            const size_t row = (size_t)positions[token];
            const float *cos_row = cos_table + row * cos_stride;
            const float *sin_row = sin_table + row * sin_stride;
            const size_t token_base = token * heads * dim;

            for (size_t h = 0; h < heads; ++h) {
                const float *xh = x + token_base + h * dim;
                float *yh = y + token_base + h * dim;
                float sum = 0.0f;

                for (size_t i = 0; i < dim; ++i) {
                    const float v = xh[i];
                    sum += v * v;
                }

                const float inv_rms =
                    1.0f / sqrtf(sum / (float)dim + 1.0e-6f);

                for (size_t i = 0; i < half; ++i) {
                    const float x0 = (xh[i] * inv_rms) * weight[i];
                    const float x1 =
                        (xh[i + half] * inv_rms) * weight[i + half];
                    const float c = cos_row[i];
                    const float sn = sin_row[i];

                    yh[i] = x0 * c - x1 * sn;
                    yh[i + half] = x1 * c + x0 * sn;
                }
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *q_weight_tensor = &inputs[2];
    const AmebenchTensor *k_weight_tensor = &inputs[3];
    const AmebenchTensor *cos_tensor = &inputs[4];
    const AmebenchTensor *sin_tensor = &inputs[5];
    const AmebenchTensor *positions_tensor = &inputs[6];

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        q_weight_tensor->ndim != 1 || k_weight_tensor->ndim != 1 ||
        cos_tensor->ndim != 2 || sin_tensor->ndim != 2 ||
        positions_tensor->ndim != 2) {
        return;
    }

    if (q_tensor->shape == NULL || k_tensor->shape == NULL ||
        q_weight_tensor->shape == NULL || k_weight_tensor->shape == NULL ||
        cos_tensor->shape == NULL || sin_tensor->shape == NULL ||
        positions_tensor->shape == NULL) {
        return;
    }

    const uint64_t batch64 = q_tensor->shape[0];
    const uint64_t seq64 = q_tensor->shape[1];
    const uint64_t q_heads64 = q_tensor->shape[2];
    const uint64_t dim64 = q_tensor->shape[3];
    const uint64_t k_heads64 = k_tensor->shape[2];

    if (dim64 == 0 || (dim64 & 1u) != 0) {
        return;
    }

    if (k_tensor->shape[0] != batch64 ||
        k_tensor->shape[1] != seq64 ||
        k_tensor->shape[3] != dim64 ||
        q_weight_tensor->shape[0] != dim64 ||
        k_weight_tensor->shape[0] != dim64 ||
        positions_tensor->shape[0] != batch64 ||
        positions_tensor->shape[1] != seq64 ||
        cos_tensor->shape[0] != sin_tensor->shape[0]) {
        return;
    }

    const uint64_t half64 = dim64 / 2;
    if (cos_tensor->shape[1] < half64 ||
        sin_tensor->shape[1] < half64) {
        return;
    }

    const float *q = (const float *)q_tensor->data;
    const float *k = (const float *)k_tensor->data;
    const float *q_weight = (const float *)q_weight_tensor->data;
    const float *k_weight = (const float *)k_weight_tensor->data;
    const float *cos_table = (const float *)cos_tensor->data;
    const float *sin_table = (const float *)sin_tensor->data;
    const int32_t *positions = (const int32_t *)positions_tensor->data;
    float *q_out = (float *)outputs[0].data;
    float *k_out = (float *)outputs[1].data;

    if (q == NULL || k == NULL || q_weight == NULL || k_weight == NULL ||
        cos_table == NULL || sin_table == NULL || positions == NULL ||
        q_out == NULL || k_out == NULL) {
        return;
    }

    const size_t batch = (size_t)batch64;
    const size_t seq = (size_t)seq64;
    const size_t q_heads = (size_t)q_heads64;
    const size_t k_heads = (size_t)k_heads64;
    const size_t dim = (size_t)dim64;
    const size_t table_rows = (size_t)cos_tensor->shape[0];
    const size_t cos_stride = (size_t)cos_tensor->shape[1];
    const size_t sin_stride = (size_t)sin_tensor->shape[1];

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            const int32_t position = positions[b * seq + s];
            if (position < 0 || (uint64_t)position >= (uint64_t)table_rows) {
                return;
            }
        }
    }

    qk_rmsnorm_rope_run(
        q, q_out, q_weight, positions, cos_table, sin_table,
        batch, seq, q_heads, dim, cos_stride, sin_stride);

    qk_rmsnorm_rope_run(
        k, k_out, k_weight, positions, cos_table, sin_table,
        batch, seq, k_heads, dim, cos_stride, sin_stride);
}
