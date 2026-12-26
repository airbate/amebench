#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *k_cache = (const float *)inputs[1].data;
    const float *v_cache = (const float *)inputs[2].data;
    const int32_t *block_table = (const int32_t *)inputs[3].data;
    const int32_t *sequence_lengths = (const int32_t *)inputs[4].data;
    float *out = (float *)outputs[0].data;

    const uint64_t batch = inputs[0].shape[0];
    const uint64_t num_q_heads = inputs[0].shape[1];
    const uint64_t head_dim = inputs[0].shape[3];
    const uint64_t num_kv_heads = inputs[1].shape[1];
    const uint64_t block_size = inputs[1].shape[2];
    const uint64_t table_stride = inputs[3].shape[1];
    const uint64_t q_heads_per_kv = num_q_heads / num_kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);

    for (uint64_t b = 0; b < batch; ++b) {
        int32_t signed_length = sequence_lengths[b];
        uint64_t sequence_length = signed_length > 0
                                       ? (uint64_t)signed_length
                                       : 0;

        for (uint64_t h = 0; h < num_q_heads; ++h) {
            const uint64_t kv_head = h / q_heads_per_kv;
            const uint64_t q_offset = (b * num_q_heads + h) * head_dim;
            const float *query = q + q_offset;
            float *output = out + q_offset;

            if (sequence_length == 0) {
                for (uint64_t d = 0; d < head_dim; ++d) {
                    output[d] = 0.0f;
                }
                continue;
            }

            float max_score = -INFINITY;
            for (uint64_t j = 0; j < sequence_length; ++j) {
                const int32_t physical_block =
                    block_table[b * table_stride + j / block_size];
                const uint64_t slot = j % block_size;
                const uint64_t cache_offset =
                    (((uint64_t)physical_block * num_kv_heads + kv_head) *
                         block_size +
                     slot) *
                    head_dim;
                const float *key = k_cache + cache_offset;

                float score = 0.0f;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    score += query[d] * key[d];
                }
                score *= scale;
                if (score > max_score) {
                    max_score = score;
                }
            }

            for (uint64_t d = 0; d < head_dim; ++d) {
                output[d] = 0.0f;
            }

            float denominator = 0.0f;
            for (uint64_t j = 0; j < sequence_length; ++j) {
                const int32_t physical_block =
                    block_table[b * table_stride + j / block_size];
                const uint64_t slot = j % block_size;
                const uint64_t cache_offset =
                    (((uint64_t)physical_block * num_kv_heads + kv_head) *
                         block_size +
                     slot) *
                    head_dim;
                const float *key = k_cache + cache_offset;
                const float *value = v_cache + cache_offset;

                float score = 0.0f;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    score += query[d] * key[d];
                }
                score *= scale;

                const float weight = expf(score - max_score);
                denominator += weight;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    output[d] += weight * value[d];
                }
            }

            for (uint64_t d = 0; d < head_dim; ++d) {
                output[d] /= denominator;
            }
        }
    }
}
