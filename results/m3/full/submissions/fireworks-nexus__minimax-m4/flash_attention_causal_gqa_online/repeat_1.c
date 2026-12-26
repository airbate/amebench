#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float dot_f32(const float *a, const float *b, uint64_t n)
{
    float sum = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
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
    AmebenchTensor *out_tensor = &outputs[0];

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        v_tensor->ndim != 4 || out_tensor->ndim != 4 ||
        q_tensor->shape == NULL || k_tensor->shape == NULL ||
        v_tensor->shape == NULL || out_tensor->shape == NULL) {
        return;
    }

    const uint64_t batch = q_tensor->shape[0];
    const uint64_t heads = q_tensor->shape[1];
    const uint64_t q_len = q_tensor->shape[2];
    const uint64_t head_dim = q_tensor->shape[3];

    const uint64_t kv_heads = k_tensor->shape[1];
    const uint64_t k_len = k_tensor->shape[2];

    if (k_tensor->shape[0] != batch || k_tensor->shape[3] != head_dim ||
        v_tensor->shape[0] != batch || v_tensor->shape[1] != kv_heads ||
        v_tensor->shape[2] != k_len || v_tensor->shape[3] != head_dim ||
        out_tensor->shape[0] != batch || out_tensor->shape[1] != heads ||
        out_tensor->shape[2] != q_len || out_tensor->shape[3] != head_dim) {
        return;
    }

    if (head_dim == 0 || heads == 0 || kv_heads == 0 ||
        heads % kv_heads != 0) {
        return;
    }

    const uint64_t group = heads / kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);

    const float *q = (const float *)q_tensor->data;
    const float *k = (const float *)k_tensor->data;
    const float *v = (const float *)v_tensor->data;
    float *out = (float *)out_tensor->data;

    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t h = 0; h < heads; ++h) {
            const uint64_t kv_head = h / group;
            const float *k_head =
                k + ((b * kv_heads + kv_head) * k_len) * head_dim;
            const float *v_head =
                v + ((b * kv_heads + kv_head) * k_len) * head_dim;

            for (uint64_t i = 0; i < q_len; ++i) {
                const float *q_row =
                    q + (((b * heads + h) * q_len + i) * head_dim);
                float *out_row =
                    out + (((b * heads + h) * q_len + i) * head_dim);

                uint64_t nkeys = k_len;
                if (i < k_len) {
                    nkeys = i + 1;
                }

                if (nkeys == 0) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_row[d] = 0.0f;
                    }
                    continue;
                }

                float max_score =
                    dot_f32(q_row, k_head, head_dim) * scale;
                float sum = 1.0f;

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out_row[d] = v_head[d];
                }

                for (uint64_t j = 1; j < nkeys; ++j) {
                    const float *k_row = k_head + j * head_dim;
                    const float *v_row = v_head + j * head_dim;
                    const float score =
                        dot_f32(q_row, k_row, head_dim) * scale;

                    if (score > max_score) {
                        const float rescale =
                            expf(max_score - score);
                        sum = sum * rescale + 1.0f;
                        for (uint64_t d = 0; d < head_dim; ++d) {
                            out_row[d] =
                                out_row[d] * rescale + v_row[d];
                        }
                        max_score = score;
                    } else {
                        const float weight =
                            (score == max_score) ? 1.0f :
                            expf(score - max_score);
                        sum += weight;
                        for (uint64_t d = 0; d < head_dim; ++d) {
                            out_row[d] += weight * v_row[d];
                        }
                    }
                }

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out_row[d] /= sum;
                }
            }
        }
    }
}
