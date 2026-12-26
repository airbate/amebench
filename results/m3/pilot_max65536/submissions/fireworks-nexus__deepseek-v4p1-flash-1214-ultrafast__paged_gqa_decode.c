#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>
#include <stddef.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q_t = &inputs[0];
    const AmebenchTensor *k_t = &inputs[1];
    const AmebenchTensor *v_t = &inputs[2];
    const AmebenchTensor *bt_t = &inputs[3];
    const AmebenchTensor *sl_t = &inputs[4];

    const float *q = (const float *)q_t->data;
    const float *k_cache = (const float *)k_t->data;
    const float *v_cache = (const float *)v_t->data;
    const int32_t *block_table = (const int32_t *)bt_t->data;
    const int32_t *sequence_lengths = (const int32_t *)sl_t->data;
    float *out = (float *)outputs[0].data;

    const uint64_t batch = q_t->shape[0];
    const uint64_t num_q_heads = q_t->shape[1];
    const uint64_t q_seq = q_t->shape[2];
    const uint64_t head_dim = q_t->shape[3];

    const uint64_t num_blocks = k_t->shape[0];
    const uint64_t num_kv_heads = k_t->shape[1];
    const uint64_t block_size = k_t->shape[2];
    const uint64_t max_blocks_per_seq = bt_t->shape[1];

    const float scale = 1.0f / sqrtf((float)head_dim);
    const uint64_t group_size = num_q_heads / num_kv_heads;

    for (uint64_t b = 0; b < batch; ++b) {
        int32_t seq_len_i = sequence_lengths[b];
        uint64_t seq_len = seq_len_i > 0 ? (uint64_t)seq_len_i : 0;

        for (uint64_t hq = 0; hq < num_q_heads; ++hq) {
            const uint64_t kv_head = hq / group_size;

            for (uint64_t qs = 0; qs < q_seq; ++qs) {
                const uint64_t out_base =
                    ((b * num_q_heads + hq) * q_seq + qs) * head_dim;
                const uint64_t q_base = out_base;

                if (seq_len == 0) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                    continue;
                }

                float max_score = -INFINITY;

                for (uint64_t j = 0; j < seq_len; ++j) {
                    const uint64_t logical_block = j / block_size;
                    const uint64_t slot = j % block_size;

                    if (logical_block >= max_blocks_per_seq) {
                        break;
                    }

                    const int32_t phys_block_i =
                        block_table[b * max_blocks_per_seq + logical_block];
                    if (phys_block_i < 0 ||
                        (uint64_t)phys_block_i >= num_blocks) {
                        continue;
                    }

                    const uint64_t phys_block = (uint64_t)phys_block_i;
                    const uint64_t k_base =
                        (((phys_block * num_kv_heads + kv_head) * block_size +
                          slot) *
                         head_dim);

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        dot += q[q_base + d] * k_cache[k_base + d];
                    }
                    const float score = dot * scale;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                if (max_score == -INFINITY) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                    continue;
                }

                float denom = 0.0f;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    out[out_base + d] = 0.0f;
                }

                for (uint64_t j = 0; j < seq_len; ++j) {
                    const uint64_t logical_block = j / block_size;
                    const uint64_t slot = j % block_size;

                    if (logical_block >= max_blocks_per_seq) {
                        break;
                    }

                    const int32_t phys_block_i =
                        block_table[b * max_blocks_per_seq + logical_block];
                    if (phys_block_i < 0 ||
                        (uint64_t)phys_block_i >= num_blocks) {
                        continue;
                    }

                    const uint64_t phys_block = (uint64_t)phys_block_i;
                    const uint64_t kv_base =
                        (((phys_block * num_kv_heads + kv_head) * block_size +
                          slot) *
                         head_dim);

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        dot += q[q_base + d] * k_cache[kv_base + d];
                    }

                    const float score = dot * scale;
                    const float weight = expf(score - max_score);
                    denom += weight;

                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[out_base + d] += weight * v_cache[kv_base + d];
                    }
                }

                if (denom > 0.0f) {
                    const float inv_denom = 1.0f / denom;
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[out_base + d] *= inv_denom;
                    }
                } else {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                }
            }
        }
    }
}
