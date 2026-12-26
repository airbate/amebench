#include "amebench_abi.h"
#include <math.h>

static inline float fp32_dot(const float *a, const float *b, uint64_t n) {
    float sum = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    AmebenchTensor *out_tensor = &outputs[0];

    const uint64_t batch = q_tensor->shape[0];
    const uint64_t num_heads = q_tensor->shape[1];
    const uint64_t query_len = q_tensor->shape[2];
    const uint64_t head_dim = q_tensor->shape[3];

    const uint64_t num_kv_heads = k_tensor->shape[1];
    const uint64_t key_len = k_tensor->shape[2];

    const float *q = (const float *)q_tensor->data;
    const float *k = (const float *)k_tensor->data;
    const float *v = (const float *)v_tensor->data;
    float *out = (float *)out_tensor->data;

    const float scale = 1.0f / sqrtf((float)head_dim);
    const uint64_t heads_per_kv = num_heads / num_kv_heads;

    for (uint64_t b = 0; b < batch; ++b) {
        for (uint64_t h = 0; h < num_heads; ++h) {
            const uint64_t kv_head = h / heads_per_kv;

            for (uint64_t qi = 0; qi < query_len; ++qi) {
                const uint64_t key_count =
                    (qi < key_len) ? (qi + 1) : key_len;

                const float *q_row =
                    q + (((b * num_heads + h) * query_len + qi) * head_dim);
                float *out_row =
                    out + (((b * num_heads + h) * query_len + qi) * head_dim);

                const float *k_base =
                    k + ((b * num_kv_heads + kv_head) * key_len * head_dim);
                const float *v_base =
                    v + ((b * num_kv_heads + kv_head) * key_len * head_dim);

                const float *k_row = k_base;
                const float *v_row = v_base;

                float max_score =
                    fp32_dot(q_row, k_row, head_dim) * scale;
                float denom = 1.0f;

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out_row[d] = v_row[d];
                }

                for (uint64_t ki = 1; ki < key_count; ++ki) {
                    k_row = k_base + ki * head_dim;
                    v_row = v_base + ki * head_dim;

                    const float score =
                        fp32_dot(q_row, k_row, head_dim) * scale;

                    if (score > max_score) {
                        const float rescale =
                            expf(max_score - score);
                        denom = denom * rescale + 1.0f;

                        for (uint64_t d = 0; d < head_dim; ++d) {
                            out_row[d] =
                                out_row[d] * rescale + v_row[d];
                        }
                        max_score = score;
                    } else {
                        const float weight =
                            expf(score - max_score);
                        denom += weight;

                        for (uint64_t d = 0; d < head_dim; ++d) {
                            out_row[d] += weight * v_row[d];
                        }
                    }
                }

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out_row[d] /= denom;
                }
            }
        }
    }
}
