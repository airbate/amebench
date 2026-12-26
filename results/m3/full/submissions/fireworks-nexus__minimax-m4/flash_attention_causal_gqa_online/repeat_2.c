#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

static inline float dot_f32(const float *a, const float *b, uint64_t n)
{
    float sum = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float product = a[i] * b[i];
        sum += product;
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *out_tensor = &outputs[0];

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        v_tensor->ndim != 4 || out_tensor->ndim != 4) {
        return;
    }
    if (q_tensor->shape == NULL || k_tensor->shape == NULL ||
        v_tensor->shape == NULL || out_tensor->shape == NULL) {
        return;
    }

    const uint64_t *q_shape = q_tensor->shape;
    const uint64_t *k_shape = k_tensor->shape;
    const uint64_t *v_shape = v_tensor->shape;
    const uint64_t *out_shape = out_tensor->shape;

    const uint64_t batch = q_shape[0];
    const uint64_t q_heads = q_shape[1];
    const uint64_t q_len = q_shape[2];
    const uint64_t qk_dim = q_shape[3];

    const uint64_t kv_heads = k_shape[1];
    const uint64_t kv_len = k_shape[2];
    const uint64_t k_dim = k_shape[3];

    const uint64_t value_dim = v_shape[3];
    const uint64_t out_dim = out_shape[3];

    if (k_shape[0] != batch || v_shape[0] != batch ||
        out_shape[0] != batch || v_shape[1] != kv_heads ||
        v_shape[2] != kv_len || out_shape[1] != q_heads ||
        out_shape[2] != q_len || k_dim != qk_dim ||
        value_dim != out_dim) {
        return;
    }
    if (q_heads == 0 || kv_heads == 0 || q_heads < kv_heads ||
        q_heads % kv_heads != 0 || qk_dim == 0) {
        return;
    }

    const uint64_t group = q_heads / kv_heads;
    const float scale = 1.0f / sqrtf((float)qk_dim);

    const float *q = (const float *)q_tensor->data;
    const float *k = (const float *)k_tensor->data;
    const float *v = (const float *)v_tensor->data;
    float *out = (float *)out_tensor->data;

    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t h = 0; h < q_heads; ++h) {
            const uint64_t kv_head = h / group;

            for (uint64_t qi = 0; qi < q_len; ++qi) {
                const uint64_t q_index =
                    (((b * q_heads + h) * q_len) + qi) * qk_dim;
                const uint64_t out_index =
                    (((b * q_heads + h) * q_len) + qi) * out_dim;

                const float *q_row = q + q_index;
                float *out_row = out + out_index;

                for (uint64_t d = 0; d < out_dim; ++d) {
                    out_row[d] = 0.0f;
                }

                float max_score = -INFINITY;
                float sum = 0.0f;
                const uint64_t nkeys =
                    (qi < kv_len) ? (qi + 1) : kv_len;

                for (uint64_t ki = 0; ki < nkeys; ++ki) {
                    const uint64_t kv_index =
                        (((b * kv_heads + kv_head) * kv_len) + ki);
                    const float *k_row = k + kv_index * qk_dim;
                    const float *v_row = v + kv_index * value_dim;

                    const float score =
                        dot_f32(q_row, k_row, qk_dim) * scale;

                    if (score > max_score) {
                        const float rescale =
                            expf(max_score - score);
                        sum *= rescale;
                        for (uint64_t d = 0; d < out_dim; ++d) {
                            out_row[d] *= rescale;
                        }
                        max_score = score;
                    }

                    const float weight = expf(score - max_score);
                    sum += weight;
                    for (uint64_t d = 0; d < out_dim; ++d) {
                        out_row[d] += weight * v_row[d];
                    }
                }

                for (uint64_t d = 0; d < out_dim; ++d) {
                    out_row[d] /= sum;
                }
            }
        }
    }
}
