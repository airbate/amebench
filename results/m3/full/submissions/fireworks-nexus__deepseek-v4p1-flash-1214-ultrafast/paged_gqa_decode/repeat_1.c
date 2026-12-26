#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline float dot_product_f32(const float *a, const float *b, uint64_t n) {
    float sum = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k_cache = (const float *)inputs[1].data;
    const float *v_cache = (const float *)inputs[2].data;
    const int32_t *block_table = (const int32_t *)inputs[3].data;
    const int32_t *sequence_lengths = (const int32_t *)inputs[4].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t Hq = inputs[0].shape[1];
    const uint64_t q_len = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];

    const uint64_t num_blocks = inputs[1].shape[0];
    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t block_size = inputs[1].shape[2];

    const uint64_t table_width = inputs[3].shape[1];

    if (B == 0 || Hq == 0 || q_len == 0 || D == 0 ||
        Hkv == 0 || block_size == 0 || num_blocks == 0) {
        return;
    }

    float *acc = (float *)malloc((size_t)D * sizeof(float));
    if (acc == NULL) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)D);
    const uint64_t group_size = (Hq >= Hkv) ? (Hq / Hkv) : 1;

    for (uint64_t b = 0; b < B; ++b) {
        int32_t len = sequence_lengths[b];
        if (len < 0) {
            len = 0;
        }

        for (uint64_t hq = 0; hq < Hq; ++hq) {
            uint64_t kvh = hq / group_size;
            if (kvh >= Hkv) {
                kvh = Hkv - 1;
            }

            for (uint64_t qpos = 0; qpos < q_len; ++qpos) {
                const uint64_t q_index =
                    ((b * Hq + hq) * q_len + qpos) * D;
                const float *q_ptr = q + q_index;
                float *out_ptr = out + q_index;

                float max_score = -INFINITY;
                int any_valid = 0;

                for (int32_t j = 0; j < len; ++j) {
                    const uint64_t block_pos = (uint64_t)j / block_size;
                    if (block_pos >= table_width) {
                        break;
                    }

                    const int32_t block_idx =
                        block_table[b * table_width + block_pos];
                    if (block_idx < 0 ||
                        (uint64_t)block_idx >= num_blocks) {
                        continue;
                    }

                    const uint64_t slot = (uint64_t)j % block_size;
                    const uint64_t kv_index =
                        (((uint64_t)block_idx * Hkv + kvh) * block_size +
                         slot) * D;
                    const float *k_ptr = k_cache + kv_index;

                    const float dot = dot_product_f32(q_ptr, k_ptr, D);
                    const float score = dot * scale;

                    if (score > max_score) {
                        max_score = score;
                    }
                    any_valid = 1;
                }

                if (!any_valid) {
                    for (uint64_t d = 0; d < D; ++d) {
                        out_ptr[d] = 0.0f;
                    }
                    continue;
                }

                for (uint64_t d = 0; d < D; ++d) {
                    acc[d] = 0.0f;
                }

                float weight_sum = 0.0f;

                for (int32_t j = 0; j < len; ++j) {
                    const uint64_t block_pos = (uint64_t)j / block_size;
                    if (block_pos >= table_width) {
                        break;
                    }

                    const int32_t block_idx =
                        block_table[b * table_width + block_pos];
                    if (block_idx < 0 ||
                        (uint64_t)block_idx >= num_blocks) {
                        continue;
                    }

                    const uint64_t slot = (uint64_t)j % block_size;
                    const uint64_t kv_index =
                        (((uint64_t)block_idx * Hkv + kvh) * block_size +
                         slot) * D;
                    const float *k_ptr = k_cache + kv_index;
                    const float *v_ptr = v_cache + kv_index;

                    const float dot = dot_product_f32(q_ptr, k_ptr, D);
                    const float score = dot * scale;
                    const float w = expf(score - max_score);

                    weight_sum += w;
                    for (uint64_t d = 0; d < D; ++d) {
                        acc[d] += w * v_ptr[d];
                    }
                }

                const float inv_sum = 1.0f / weight_sum;
                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] = acc[d] * inv_sum;
                }
            }
        }
    }

    free(acc);
}
