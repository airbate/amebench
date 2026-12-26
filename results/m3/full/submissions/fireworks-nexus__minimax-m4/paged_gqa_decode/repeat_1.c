#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float amebench_dot_f32(const float *a, const float *b,
                                     size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *table_tensor = &inputs[3];
    const AmebenchTensor *length_tensor = &inputs[4];

    const float *q = (const float *)q_tensor->data;
    const float *k_cache = (const float *)k_tensor->data;
    const float *v_cache = (const float *)v_tensor->data;
    const int32_t *block_table = (const int32_t *)table_tensor->data;
    const int32_t *sequence_lengths = (const int32_t *)length_tensor->data;
    float *out = (float *)outputs[0].data;

    const size_t batch = (size_t)q_tensor->shape[0];
    const size_t q_heads = (size_t)q_tensor->shape[1];
    const size_t q_len = (size_t)q_tensor->shape[2];
    const size_t head_dim = (size_t)q_tensor->shape[3];

    const size_t num_blocks = (size_t)k_tensor->shape[0];
    const size_t kv_heads = (size_t)k_tensor->shape[1];
    const size_t block_size = (size_t)k_tensor->shape[2];
    const size_t max_blocks = (size_t)table_tensor->shape[1];

    if (batch == 0 || q_heads == 0 || q_len == 0 || head_dim == 0) {
        return;
    }

    if (kv_heads == 0 || block_size == 0) {
        const size_t total = batch * q_heads * q_len * head_dim;
        for (size_t i = 0; i < total; ++i) {
            out[i] = 0.0f;
        }
        return;
    }

    const int grouped = (q_heads >= kv_heads) &&
                        (q_heads % kv_heads == 0);
    const size_t group_size = grouped ? q_heads / kv_heads : 1;
    const size_t capacity = max_blocks * block_size;
    const float scale = 1.0f / sqrtf((float)head_dim);

    for (size_t b = 0; b < batch; ++b) {
        const size_t table_row = b * max_blocks;
        const int32_t requested_length = sequence_lengths[b];

        size_t n_tokens = 0;
        if (requested_length > 0) {
            n_tokens = (size_t)requested_length;
            if (n_tokens > capacity) {
                n_tokens = capacity;
            }
        }

        size_t valid_tokens = 0;
        for (size_t j = 0; j < n_tokens; ++j) {
            const int32_t block_id =
                block_table[table_row + j / block_size];
            if (block_id < 0 || (size_t)block_id >= num_blocks) {
                break;
            }
            ++valid_tokens;
        }

        for (size_t h = 0; h < q_heads; ++h) {
            const size_t kv_head =
                grouped ? h / group_size : h % kv_heads;

            for (size_t qi = 0; qi < q_len; ++qi) {
                const size_t offset =
                    (((b * q_heads + h) * q_len + qi) * head_dim);
                const float *q_vec = q + offset;
                float *out_vec = out + offset;

                if (valid_tokens == 0) {
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] = 0.0f;
                    }
                    continue;
                }

                float max_score = -INFINITY;

                for (size_t j = 0; j < valid_tokens; ++j) {
                    const size_t logical_block = j / block_size;
                    const size_t slot = j % block_size;
                    const size_t physical_block =
                        (size_t)block_table[table_row + logical_block];
                    const float *k_vec =
                        k_cache +
                        (((physical_block * kv_heads + kv_head) * block_size +
                          slot) * head_dim);

                    const float score =
                        amebench_dot_f32(q_vec, k_vec, head_dim) * scale;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                for (size_t d = 0; d < head_dim; ++d) {
                    out_vec[d] = 0.0f;
                }

                float denom = 0.0f;

                for (size_t j = 0; j < valid_tokens; ++j) {
                    const size_t logical_block = j / block_size;
                    const size_t slot = j % block_size;
                    const size_t physical_block =
                        (size_t)block_table[table_row + logical_block];
                    const size_t cache_offset =
                        (((physical_block * kv_heads + kv_head) * block_size +
                          slot) * head_dim);
                    const float *k_vec = k_cache + cache_offset;
                    const float *v_vec = v_cache + cache_offset;

                    const float score =
                        amebench_dot_f32(q_vec, k_vec, head_dim) * scale;
                    const float weight = expf(score - max_score);

                    denom += weight;
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] += weight * v_vec[d];
                    }
                }

                if (denom > 0.0f) {
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] /= denom;
                    }
                } else {
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] = 0.0f;
                    }
                }
            }
        }
    }
}
