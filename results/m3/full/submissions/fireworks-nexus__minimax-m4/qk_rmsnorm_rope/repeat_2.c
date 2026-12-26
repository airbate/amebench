#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void qk_rmsnorm_rope_run(
    const float *x,
    const float *weight,
    const float *cos_table,
    const float *sin_table,
    const int32_t *positions,
    float *y,
    size_t batch,
    size_t seq,
    size_t heads,
    size_t dim,
    size_t position_stride,
    size_t cos_stride,
    size_t sin_stride)
{
    const size_t half = dim >> 1;
    const float dim_f = (float)dim;
    const float eps = 1.0e-6f;

    if (dim == 0 || (dim & 1u) != 0u) {
        return;
    }

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            const int32_t position = positions[b * position_stride + s];
            const size_t row = (size_t)position;
            const float *cos_row = cos_table + row * cos_stride;
            const float *sin_row = sin_table + row * sin_stride;
            const size_t token = b * seq + s;

            for (size_t h = 0; h < heads; ++h) {
                const size_t offset = (token * heads + h) * dim;
                const float *xh = x + offset;
                float *yh = y + offset;

                float sum = 0.0f;
                for (size_t i = 0; i < dim; ++i) {
                    const float value = xh[i];
                    const float square = value * value;
                    sum += square;
                }

                const float mean = sum / dim_f;
                const float variance = mean + eps;
                const float rms = sqrtf(variance);
                const float scale = 1.0f / rms;

                for (size_t i = 0; i < half; ++i) {
                    const float first = (xh[i] * scale) * weight[i];
                    const float second = (xh[i + half] * scale) * weight[i + half];
                    const float cosine = cos_row[i];
                    const float sine = sin_row[i];

                    yh[i] = first * cosine - second * sine;
                    yh[i + half] = second * cosine + first * sine;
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
    const AmebenchTensor *cos_tensor = &inputs[4];
    const AmebenchTensor *sin_tensor = &inputs[5];
    const AmebenchTensor *positions = &inputs[6];

    const size_t position_stride = (size_t)positions->shape[1];
    const size_t cos_stride = (size_t)cos_tensor->shape[1];
    const size_t sin_stride = (size_t)sin_tensor->shape[1];

    qk_rmsnorm_rope_run(
        (const float *)q->data,
        (const float *)q_weight->data,
        (const float *)cos_tensor->data,
        (const float *)sin_tensor->data,
        (const int32_t *)positions->data,
        (float *)outputs[0].data,
        (size_t)q->shape[0],
        (size_t)q->shape[1],
        (size_t)q->shape[2],
        (size_t)q->shape[3],
        position_stride,
        cos_stride,
        sin_stride);

    qk_rmsnorm_rope_run(
        (const float *)k->data,
        (const float *)k_weight->data,
        (const float *)cos_tensor->data,
        (const float *)sin_tensor->data,
        (const int32_t *)positions->data,
        (float *)outputs[1].data,
        (size_t)k->shape[0],
        (size_t)k->shape[1],
        (size_t)k->shape[2],
        (size_t)k->shape[3],
        position_stride,
        cos_stride,
        sin_stride);
}
