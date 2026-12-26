#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline float ame_dot_f32(const float *a, const float *b, size_t n)
{
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline void ame_axpy_f32(float *dst, const float *src, float weight,
                                size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dst[i] += weight * src[i];
    }
}

static inline size_t ame_select_kv_head(size_t q_head, size_t q_heads,
                                        size_t kv_heads)
{
    if (q_heads == kv_heads) {
        return q_head;
    }
    if (kv_heads == 1) {
        return 0;
    }
    if (q_heads > kv_heads && (q_heads % kv_heads) == 0) {
        return q_head / (q_heads / kv_heads);
    }
    if (q_head < kv_heads) {
        return q_head;
    }
    return q_head % kv_heads;
}

static void ame_attention_with_scores(
    const float *q_row,
    const float *k_base,
    const float *v_base,
    float *out_row,
    size_t length,
    size_t qk_width,
    size_t value_width,
    size_t k_row_stride,
    size_t v_row_stride,
    float scale,
    float *scores)
{
    float max_score = -INFINITY;

    for (size_t t = 0; t < length; ++t) {
        const float *k_row = k_base + t * k_row_stride;
        const float score = ame_dot_f32(q_row, k_row, qk_width) * scale;
        scores[t] = score;
        if (score > max_score) {
            max_score = score;
        }
    }

    float sum = 0.0f;
    for (size_t t = 0; t < length; ++t) {
        const float p = expf(scores[t] - max_score);
        scores[t] = p;
        sum += p;
    }

    for (size_t i = 0; i < value_width; ++i) {
        out_row[i] = 0.0f;
    }

    for (size_t t = 0; t < length; ++t) {
        const float p = scores[t] / sum;
        const float *v_row = v_base + t * v_row_stride;
        ame_axpy_f32(out_row, v_row, p, value_width);
    }
}

static void ame_attention_online(
    const float *q_row,
    const float *k_base,
    const float *v_base,
    float *out_row,
    size_t length,
    size_t qk_width,
    size_t value_width,
    size_t k_row_stride,
    size_t v_row_stride,
    float scale)
{
    for (size_t i = 0; i < value_width; ++i) {
        out_row[i] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum = 0.0f;

    for (size_t t = 0; t < length; ++t) {
        const float *k_row = k_base + t * k_row_stride;
        const float *v_row = v_base + t * v_row_stride;
        const float score = ame_dot_f32(q_row, k_row, qk_width) * scale;

        if (score > max_score) {
            if (max_score != -INFINITY) {
                const float rescale = expf(max_score - score);
                sum *= rescale;
                for (size_t i = 0; i < value_width; ++i) {
                    out_row[i] *= rescale;
                }
            }
            max_score = score;
        }

        const float p = expf(score - max_score);
        sum += p;
        ame_axpy_f32(out_row, v_row, p, value_width);
    }

    for (size_t i = 0; i < value_width; ++i) {
        out_row[i] /= sum;
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *length_tensor = &inputs[3];
    const AmebenchTensor *out_tensor = &outputs[0];

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        v_tensor->ndim != 4 || length_tensor->ndim != 1 ||
        out_tensor->ndim != 4) {
        return;
    }

    if (q_tensor->shape == NULL || k_tensor->shape == NULL ||
        v_tensor->shape == NULL || length_tensor->shape == NULL ||
        out_tensor->shape == NULL) {
        return;
    }

    const uint64_t *q_shape = q_tensor->shape;
    const uint64_t *k_shape = k_tensor->shape;
    const uint64_t *v_shape = v_tensor->shape;
    const uint64_t *length_shape = length_tensor->shape;
    const uint64_t *out_shape = out_tensor->shape;

    if (k_shape[0] != q_shape[0] || v_shape[0] != q_shape[0] ||
        k_shape[1] != v_shape[1] || k_shape[2] != v_shape[2] ||
        k_shape[3] != q_shape[3] || out_shape[0] != q_shape[0] ||
        out_shape[1] != q_shape[1] || out_shape[2] != q_shape[2] ||
        out_shape[3] != v_shape[3] || length_shape[0] < q_shape[0]) {
        return;
    }

    const size_t batch = (size_t)q_shape[0];
    const size_t q_heads = (size_t)q_shape[1];
    const size_t q_tokens = (size_t)q_shape[2];
    const size_t qk_width = (size_t)q_shape[3];
    const size_t seq_capacity = (size_t)k_shape[1];
    const size_t kv_heads = (size_t)k_shape[2];
    const size_t value_width = (size_t)v_shape[3];

    if (batch == 0 || q_heads == 0 || q_tokens == 0 ||
        value_width == 0 || kv_heads == 0) {
        return;
    }

    const float *q_data = (const float *)q_tensor->data;
    const float *k_data = (const float *)k_tensor->data;
    const float *v_data = (const float *)v_tensor->data;
    const int32_t *lengths = (const int32_t *)length_tensor->data;
    float *out_data = (float *)out_tensor->data;

    if (q_data == NULL || lengths == NULL || out_data == NULL) {
        return;
    }
    if (seq_capacity != 0 && (k_data == NULL || v_data == NULL)) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)qk_width);
    const size_t k_row_stride = kv_heads * qk_width;
    const size_t v_row_stride = kv_heads * value_width;

    float *scores = NULL;
    if (seq_capacity != 0 &&
        seq_capacity <= (size_t)-1 / sizeof(float)) {
        scores = (float *)malloc(seq_capacity * sizeof(float));
    }

    for (size_t b = 0; b < batch; ++b) {
        const int32_t raw_length = lengths[b];
        size_t length = 0;

        if (raw_length > 0) {
            if ((uint64_t)raw_length >= (uint64_t)seq_capacity) {
                length = seq_capacity;
            } else {
                length = (size_t)raw_length;
            }
        }

        for (size_t h = 0; h < q_heads; ++h) {
            const size_t kv_head = ame_select_kv_head(h, q_heads, kv_heads);

            for (size_t qi = 0; qi < q_tokens; ++qi) {
                const size_t q_index =
                    (((b * q_heads + h) * q_tokens + qi) * qk_width);
                const size_t out_index =
                    (((b * q_heads + h) * q_tokens + qi) * value_width);
                const float *q_row = q_data + q_index;
                float *out_row = out_data + out_index;

                if (length == 0) {
                    for (size_t i = 0; i < value_width; ++i) {
                        out_row[i] = 0.0f;
                    }
                    continue;
                }

                const float *k_base =
                    k_data + (b * seq_capacity) * k_row_stride +
                    kv_head * qk_width;
                const float *v_base =
                    v_data + (b * seq_capacity) * v_row_stride +
                    kv_head * value_width;

                if (scores != NULL) {
                    ame_attention_with_scores(
                        q_row, k_base, v_base, out_row, length, qk_width,
                        value_width, k_row_stride, v_row_stride, scale,
                        scores);
                } else {
                    ame_attention_online(
                        q_row, k_base, v_base, out_row, length, qk_width,
                        value_width, k_row_stride, v_row_stride, scale);
                }
            }
        }
    }

    free(scores);
}
