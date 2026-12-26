#include "amebench_abi.h"
#include <math.h>

static inline float dot_f32(const float *a, const float *b, uint64_t n) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k_cache = (const float *)inputs[1].data;
    const float *v_cache = (const float *)inputs[2].data;
    const int32_t *block_table = (const int32_t *)inputs[3].data;
    const int32_t *sequence_lengths = (const int32_t *)inputs[4].data;
    float *out = (float *)outputs[0].data;

    const uint64_t *q_shape = inputs[0].shape;
    const uint64_t *k_shape = inputs[1].shape;
    const uint64_t *bt_shape = inputs[3].shape;

    const uint64_t batch = q_shape[0];
    const uint64_t num_q_heads = q_shape[1];
    const uint64_t q_len = q_shape[2];
    const uint64_t head_dim = q_shape[3];

    const uint64_t num_blocks = k_shape[0];
    const uint64_t num_kv_heads = k_shape[1];
    const uint64_t block_size = k_shape[2];
    const uint64_t max_blocks_per_seq = bt_shape[1];

    if (batch == 0 || num_q_heads == 0 || q_len == 0 || head_dim == 0) {
        return;
    }

    const uint64_t group_size = num_q_heads / num_kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const uint64_t max_logical_tokens = max_blocks_per_seq * block_size;

    for (uint64_t b = 0; b < batch; ++b) {
        int32_t seq_len_i32 = sequence_lengths[b];
        uint64_t seq_len = 0;
        if (seq_len_i32 > 0) {
            seq_len = (uint64_t)seq_len_i32;
            if (seq_len > max_logical_tokens) {
                seq_len = max_logical_tokens;
            }
        }

        for (uint64_t h = 0; h < num_q_heads; ++h) {
            const uint64_t kv_head = h / group_size;

            for (uint64_t t = 0; t < q_len; ++t) {
                const uint64_t q_offset =
                    ((b * num_q_heads + h) * q_len + t) * head_dim;
                const float *q_ptr = q + q_offset;
                float *out_ptr = out + q_offset;

                if (seq_len == 0) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_ptr[d] = 0.0f;
                    }
                    continue;
                }

                float max_score = -INFINITY;

                for (uint64_t j = 0; j < seq_len; ++j) {
                    const uint64_t logical_block = j / block_size;
                    const uint64_t slot = j % block_size;
                    const int32_t phys_block_i32 =
                        block_table[b * max_blocks_per_seq + logical_block];

                    if (phys_block_i32 < 0 ||
                        (uint64_t)phys_block_i32 >= num_blocks) {
                        continue;
                    }

                    const uint64_t phys_block = (uint64_t)phys_block_i32;
                    const uint64_t k_offset =
                        (((phys_block * num_kv_heads + kv_head) * block_size +
                          slot) *
                         head_dim);
                    const float *k_ptr = k_cache + k_offset;

                    const float score = dot_f32(q_ptr, k_ptr, head_dim) * scale;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                if (max_score == -INFINITY) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_ptr[d] = 0.0f;
                    }
                    continue;
                }

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out_ptr[d] = 0.0f;
                }

                float sum_exp = 0.0f;

                for (uint64_t j = 0; j < seq_len; ++j) {
                    const uint64_t logical_block = j / block_size;
                    const uint64_t slot = j % block_size;
                    const int32_t phys_block_i32 =
                        block_table[b * max_blocks_per_seq + logical_block];

                    if (phys_block_i32 < 0 ||
                        (uint64_t)phys_block_i32 >= num_blocks) {
                        continue;
                    }

                    const uint64_t phys_block = (uint64_t)phys_block_i32;
                    const uint64_t kv_offset =
                        (((phys_block * num_kv_heads + kv_head) * block_size +
                          slot) *
                         head_dim);
                    const float *k_ptr = k_cache + kv_offset;
                    const float *v_ptr = v_cache + kv_offset;

                    const float score = dot_f32(q_ptr, k_ptr, head_dim) * scale;
                    const float weight = expf(score - max_score);
                    sum_exp += weight;

                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_ptr[d] += weight * v_ptr[d];
                    }
                }

                if (sum_exp > 0.0f) {
                    const float inv_sum = 1.0f / sum_exp;
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_ptr[d] *= inv_sum;
                    }
                } else {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out_ptr[d] = 0.0f;
                    }
                }
            }
        }
    }
}
