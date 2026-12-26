#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static inline float ame_dot_f32(const float *a, const float *b,
                                uint64_t count) {
    float sum = 0.0f;
    for (uint64_t i = 0; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *table_tensor = &inputs[3];
    const AmebenchTensor *length_tensor = &inputs[4];
    AmebenchTensor *out_tensor = &outputs[0];

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        v_tensor->ndim != 4 || table_tensor->ndim != 2 ||
        length_tensor->ndim != 1 || out_tensor->ndim != 4) {
        return;
    }

    const uint64_t batch = q_tensor->shape[0];
    const uint64_t q_heads = q_tensor->shape[1];
    const uint64_t q_length = q_tensor->shape[2];
    const uint64_t head_dim = q_tensor->shape[3];

    const uint64_t num_blocks = k_tensor->shape[0];
    const uint64_t kv_heads = k_tensor->shape[1];
    const uint64_t block_size = k_tensor->shape[2];
    const uint64_t table_cols = table_tensor->shape[1];

    if (k_tensor->shape[3] != head_dim ||
        v_tensor->shape[0] != num_blocks ||
        v_tensor->shape[1] != kv_heads ||
        v_tensor->shape[2] != block_size ||
        v_tensor->shape[3] != head_dim ||
        table_tensor->shape[0] != batch ||
        length_tensor->shape[0] != batch ||
        out_tensor->shape[0] != batch ||
        out_tensor->shape[1] != q_heads ||
        out_tensor->shape[2] != q_length ||
        out_tensor->shape[3] != head_dim) {
        return;
    }

    if (q_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        block_size == 0 || (q_heads % kv_heads) != 0) {
        return;
    }

    const float *q_data = (const float *)q_tensor->data;
    const float *k_data = (const float *)k_tensor->data;
    const float *v_data = (const float *)v_tensor->data;
    const int32_t *block_table = (const int32_t *)table_tensor->data;
    const int32_t *sequence_lengths =
        (const int32_t *)length_tensor->data;
    float *out_data = (float *)out_tensor->data;

    const uint64_t q_per_kv_head = q_heads / kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const uint64_t table_capacity = table_cols * block_size;

    for (uint64_t b = 0; b < batch; ++b) {
        uint64_t length = 0;
        if (sequence_lengths[b] > 0) {
            length = (uint64_t)sequence_lengths[b];
        }
        if (length > table_capacity) {
            length = table_capacity;
        }

        /* Determine the readable prefix without touching padding entries. */
        uint64_t valid_length = 0;
        const uint64_t requested_blocks =
            length / block_size + ((length % block_size) != 0);
        for (uint64_t logical_block = 0;
             logical_block < requested_blocks; ++logical_block) {
            const int32_t physical_block =
                block_table[b * table_cols + logical_block];
            if (physical_block < 0 ||
                (uint64_t)physical_block >= num_blocks) {
                break;
            }

            uint64_t block_end = (logical_block + 1) * block_size;
            if (block_end > length) {
                block_end = length;
            }
            valid_length = block_end;
        }

        const uint64_t valid_blocks =
            valid_length / block_size +
            ((valid_length % block_size) != 0);

        for (uint64_t q_head = 0; q_head < q_heads; ++q_head) {
            const uint64_t kv_head = q_head / q_per_kv_head;

            for (uint64_t query = 0; query < q_length; ++query) {
                const uint64_t q_offset =
                    (((b * q_heads + q_head) * q_length + query) *
                     head_dim);
                const float *q = q_data + q_offset;
                float *out = out_data + q_offset;

                if (valid_length == 0) {
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        out[d] = 0.0f;
                    }
                    continue;
                }

                float max_score = -INFINITY;

                for (uint64_t logical_block = 0;
                     logical_block < valid_blocks; ++logical_block) {
                    const int32_t physical_block =
                        block_table[b * table_cols + logical_block];
                    const uint64_t block_start =
                        logical_block * block_size;
                    uint64_t block_end = block_start + block_size;
                    if (block_end > valid_length) {
                        block_end = valid_length;
                    }

                    const float *k_block =
                        k_data +
                        (((uint64_t)physical_block * kv_heads + kv_head) *
                         block_size * head_dim);

                    for (uint64_t token = block_start; token < block_end;
                         ++token) {
                        const uint64_t slot = token - block_start;
                        const float *k = k_block + slot * head_dim;
                        const float score =
                            ame_dot_f32(q, k, head_dim) * scale;
                        if (score > max_score) {
                            max_score = score;
                        }
                    }
                }

                float denominator = 0.0f;
                for (uint64_t d = 0; d < head_dim; ++d) {
                    out[d] = 0.0f;
                }

                for (uint64_t logical_block = 0;
                     logical_block < valid_blocks; ++logical_block) {
                    const int32_t physical_block =
                        block_table[b * table_cols + logical_block];
                    const uint64_t block_start =
                        logical_block * block_size;
                    uint64_t block_end = block_start + block_size;
                    if (block_end > valid_length) {
                        block_end = valid_length;
                    }

                    const uint64_t cache_block_offset =
                        ((uint64_t)physical_block * kv_heads + kv_head) *
                        block_size * head_dim;
                    const float *k_block = k_data + cache_block_offset;
                    const float *v_block = v_data + cache_block_offset;

                    for (uint64_t token = block_start; token < block_end;
                         ++token) {
                        const uint64_t slot = token - block_start;
                        const float *k = k_block + slot * head_dim;
                        const float *v = v_block + slot * head_dim;
                        const float score =
                            ame_dot_f32(q, k, head_dim) * scale;
                        const float weight = expf(score - max_score);

                        denominator += weight;
                        for (uint64_t d = 0; d < head_dim; ++d) {
                            out[d] += weight * v[d];
                        }
                    }
                }

                for (uint64_t d = 0; d < head_dim; ++d) {
                    out[d] /= denominator;
                }
            }
        }
    }
}
