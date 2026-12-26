#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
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

    const uint64_t B = q_t->shape[0];
    const uint64_t Hq = q_t->shape[1];
    const uint64_t D = q_t->shape[3];

    const uint64_t num_blocks = k_t->shape[0];
    const uint64_t Hkv = k_t->shape[1];
    const uint64_t block_size = k_t->shape[2];
    const uint64_t max_blocks = bt_t->shape[1];

    const uint64_t out_size = outputs[0].size;
    for (uint64_t i = 0; i < out_size; ++i) {
        out[i] = 0.0f;
    }

    if (B == 0 || Hq == 0 || D == 0) {
        return;
    }
    if (Hkv == 0 || block_size == 0 || max_blocks == 0 || num_blocks == 0) {
        return;
    }

    uint64_t group = Hq / Hkv;
    if (group == 0) {
        group = 1;
    }

    const float scale = 1.0f / sqrtf((float)D);
    const uint64_t capacity = max_blocks * block_size;

    for (uint64_t b = 0; b < B; ++b) {
        int64_t len = (int64_t)sequence_lengths[b];
        if (len < 0) {
            len = 0;
        }
        if ((uint64_t)len > capacity) {
            len = (int64_t)capacity;
        }

        for (uint64_t h = 0; h < Hq; ++h) {
            uint64_t kvh = h / group;
            if (kvh >= Hkv) {
                kvh = Hkv - 1;
            }

            const float *q_ptr = q + (b * Hq + h) * D;
            float *out_ptr = out + (b * Hq + h) * D;

            if (len == 0) {
                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] = 0.0f;
                }
                continue;
            }

            float max_score = -INFINITY;

            for (int64_t j = 0; j < len; ++j) {
                const uint64_t logical_block = (uint64_t)j / block_size;
                const uint64_t slot = (uint64_t)j % block_size;
                const int32_t phys_block =
                    block_table[b * max_blocks + logical_block];

                if (phys_block < 0 || (uint64_t)phys_block >= num_blocks) {
                    continue;
                }

                const float *k_ptr =
                    k_cache +
                    (((uint64_t)phys_block * Hkv + kvh) * block_size + slot) *
                        D;

                float dot = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }

                const float score = dot * scale;
                if (score > max_score) {
                    max_score = score;
                }
            }

            if (max_score == -INFINITY) {
                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] = 0.0f;
                }
                continue;
            }

            for (uint64_t d = 0; d < D; ++d) {
                out_ptr[d] = 0.0f;
            }

            float sum = 0.0f;

            for (int64_t j = 0; j < len; ++j) {
                const uint64_t logical_block = (uint64_t)j / block_size;
                const uint64_t slot = (uint64_t)j % block_size;
                const int32_t phys_block =
                    block_table[b * max_blocks + logical_block];

                if (phys_block < 0 || (uint64_t)phys_block >= num_blocks) {
                    continue;
                }

                const uint64_t base =
                    (((uint64_t)phys_block * Hkv + kvh) * block_size + slot) *
                    D;

                const float *k_ptr = k_cache + base;
                const float *v_ptr = v_cache + base;

                float dot = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }

                const float score = dot * scale;
                const float weight = expf(score - max_score);
                sum += weight;

                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] += weight * v_ptr[d];
                }
            }

            if (sum > 0.0f) {
                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] /= sum;
                }
            } else {
                for (uint64_t d = 0; d < D; ++d) {
                    out_ptr[d] = 0.0f;
                }
            }
        }
    }
}
