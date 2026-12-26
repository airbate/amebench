#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static int valid_tensor(const AmebenchTensor *t, uint64_t ndim,
                        uint64_t itemsize)
{
    uint64_t n = 1;

    if (t == NULL || t->ndim != ndim || t->itemsize != itemsize ||
        t->shape == NULL) {
        return 0;
    }

    for (uint64_t i = 0; i < ndim; ++i) {
        const uint64_t d = t->shape[i];
        if (d != 0 && n > UINT64_MAX / d) {
            return 0;
        }
        n *= d;
    }

    if (t->size != n) {
        return 0;
    }
    if (n != 0 && t->data == NULL) {
        return 0;
    }
    return 1;
}

static void rmsnorm_rope_rows(const float *restrict x,
                              float *restrict y,
                              const float *restrict weight,
                              const float *restrict cos_table,
                              const float *restrict sin_table,
                              const int32_t *restrict positions,
                              size_t batch,
                              size_t seq,
                              size_t heads,
                              size_t dim,
                              size_t cos_stride,
                              size_t sin_stride)
{
    const size_t half = dim / 2;
    const float dim_f = (float)dim;

    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            const size_t token = b * seq + s;
            const size_t pos = (size_t)positions[token];
            const float *cos_row = cos_table + pos * cos_stride;
            const float *sin_row = sin_table + pos * sin_stride;

            for (size_t h = 0; h < heads; ++h) {
                const size_t row = (token * heads + h) * dim;
                const float *x_row = x + row;
                float *y_row = y + row;

                float sum = 0.0f;
                for (size_t i = 0; i < dim; ++i) {
                    const float v = x_row[i];
                    sum += v * v;
                }

                const float mean = sum / dim_f;
                const float inv_rms =
                    1.0f / sqrtf(mean + 1.0e-6f);

                for (size_t i = 0; i < half; ++i) {
                    float first = x_row[i] * inv_rms;
                    float second = x_row[i + half] * inv_rms;

                    first *= weight[i];
                    second *= weight[i + half];

                    const float c = cos_row[i];
                    const float sn = sin_row[i];

                    y_row[i] = first * c - second * sn;
                    y_row[i + half] = second * c + first * sn;
                }
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q;
    const AmebenchTensor *k;
    const AmebenchTensor *q_weight;
    const AmebenchTensor *k_weight;
    const AmebenchTensor *cos_tensor;
    const AmebenchTensor *sin_tensor;
    const AmebenchTensor *positions_tensor;
    AmebenchTensor *q_out;
    AmebenchTensor *k_out;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    q = &inputs[0];
    k = &inputs[1];
    q_weight = &inputs[2];
    k_weight = &inputs[3];
    cos_tensor = &inputs[4];
    sin_tensor = &inputs[5];
    positions_tensor = &inputs[6];
    q_out = &outputs[0];
    k_out = &outputs[1];

    if (!valid_tensor(q, 4, sizeof(float)) ||
        !valid_tensor(k, 4, sizeof(float)) ||
        !valid_tensor(q_weight, 1, sizeof(float)) ||
        !valid_tensor(k_weight, 1, sizeof(float)) ||
        !valid_tensor(cos_tensor, 2, sizeof(float)) ||
        !valid_tensor(sin_tensor, 2, sizeof(float)) ||
        !valid_tensor(positions_tensor, 2, sizeof(int32_t)) ||
        !valid_tensor(q_out, 4, sizeof(float)) ||
        !valid_tensor(k_out, 4, sizeof(float))) {
        return;
    }

    const uint64_t batch = q->shape[0];
    const uint64_t seq = q->shape[1];
    const uint64_t q_heads = q->shape[2];
    const uint64_t dim = q->shape[3];
    const uint64_t k_heads = k->shape[2];

    if (k->shape[0] != batch || k->shape[1] != seq ||
        k->shape[3] != dim) {
        return;
    }
    if (q_weight->shape[0] != dim || k_weight->shape[0] != dim) {
        return;
    }
    if (positions_tensor->shape[0] != batch ||
        positions_tensor->shape[1] != seq) {
        return;
    }
    if (q_out->shape[0] != batch || q_out->shape[1] != seq ||
        q_out->shape[2] != q_heads || q_out->shape[3] != dim) {
        return;
    }
    if (k_out->shape[0] != batch || k_out->shape[1] != seq ||
        k_out->shape[2] != k_heads || k_out->shape[3] != dim) {
        return;
    }

    if (dim == 0 || (dim & 1u) != 0) {
        return;
    }

    const uint64_t half = dim / 2;
    const uint64_t cos_rows = cos_tensor->shape[0];
    const uint64_t sin_rows = sin_tensor->shape[0];
    const uint64_t cos_stride = cos_tensor->shape[1];
    const uint64_t sin_stride = sin_tensor->shape[1];

    if (cos_stride < half || sin_stride < half) {
        return;
    }

    if (batch == 0 || seq == 0) {
        return;
    }

    const int32_t *positions =
        (const int32_t *)positions_tensor->data;

    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t s = 0; s < seq; ++s) {
            const int32_t p = positions[b * seq + s];
            if (p < 0 || (uint64_t)p >= cos_rows ||
                (uint64_t)p >= sin_rows) {
                return;
            }
        }
    }

    rmsnorm_rope_rows((const float *)q->data,
                      (float *)q_out->data,
                      (const float *)q_weight->data,
                      (const float *)cos_tensor->data,
                      (const float *)sin_tensor->data,
                      positions,
                      (size_t)batch,
                      (size_t)seq,
                      (size_t)q_heads,
                      (size_t)dim,
                      (size_t)cos_stride,
                      (size_t)sin_stride);

    rmsnorm_rope_rows((const float *)k->data,
                      (float *)k_out->data,
                      (const float *)k_weight->data,
                      (const float *)cos_tensor->data,
                      (const float *)sin_tensor->data,
                      positions,
                      (size_t)batch,
                      (size_t)seq,
                      (size_t)k_heads,
                      (size_t)dim,
                      (size_t)cos_stride,
                      (size_t)sin_stride);
}
