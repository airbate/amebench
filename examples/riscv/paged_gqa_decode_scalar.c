#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k_cache = (const float *)inputs[1].data;
    const float *v_cache = (const float *)inputs[2].data;
    const int32_t *block_table = (const int32_t *)inputs[3].data;
    const int32_t *lengths = (const int32_t *)inputs[4].data;
    float *out = (float *)outputs[0].data;
    uint64_t batches = inputs[0].shape[0], heads = inputs[0].shape[1], width = inputs[0].shape[3];
    uint64_t kv_heads = inputs[1].shape[1], block_size = inputs[1].shape[2];
    uint64_t value_width = inputs[2].shape[3], table_columns = inputs[3].shape[1];
    uint64_t heads_per_group = heads / kv_heads;
    float scale = 1.0f / sqrtf((float)width);
    float *accumulator = (float *)malloc((size_t)value_width * sizeof(float));
    uint64_t b, h, j, d;
    if (!accumulator) return;
    for (b = 0; b < batches; ++b) {
        uint64_t length = (uint64_t)lengths[b];
        for (h = 0; h < heads; ++h) {
            uint64_t kv_head = h / heads_per_group;
            float running_max = -INFINITY, running_sum = 0.0f;
            const float *query = q + (b * heads + h) * width;
            for (d = 0; d < value_width; ++d) accumulator[d] = 0.0f;
            for (j = 0; j < length; ++j) {
                uint64_t physical = (uint64_t)block_table[b * table_columns + j / block_size];
                uint64_t slot = j % block_size;
                const float *key = k_cache + ((physical * kv_heads + kv_head) * block_size + slot) * width;
                const float *value = v_cache + ((physical * kv_heads + kv_head) * block_size + slot) * value_width;
                float score = 0.0f, new_max, old_weight, new_weight;
                for (d = 0; d < width; ++d) score += query[d] * key[d];
                score *= scale;
                new_max = fmaxf(running_max, score);
                old_weight = expf(running_max - new_max);
                new_weight = expf(score - new_max);
                running_sum = running_sum * old_weight + new_weight;
                for (d = 0; d < value_width; ++d) {
                    accumulator[d] = accumulator[d] * old_weight + new_weight * value[d];
                }
                running_max = new_max;
            }
            for (d = 0; d < value_width; ++d) out[(b * heads + h) * value_width + d] = accumulator[d] / running_sum;
        }
    }
    free(accumulator);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
