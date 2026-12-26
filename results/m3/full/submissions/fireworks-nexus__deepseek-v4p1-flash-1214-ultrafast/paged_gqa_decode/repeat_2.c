#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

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
    const uint64_t max_blocks = inputs[3].shape[1];

    if (Hkv == 0 || block_size == 0 || D == 0) {
        return;
    }

    const uint64_t group = Hq / Hkv;
    if (group == 0) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        const int32_t seq_len_i = sequence_lengths[b];
        const uint64_t seq_len = seq_len_i > 0 ? (uint64_t)seq_len_i : 0;

        for (uint64_t h = 0; h < Hq; ++h) {
            const uint64_t kvh = h / group;

            for (uint64_t qi = 0; qi < q_len; ++qi) {
                const uint64_t out_base =
                    ((b * Hq + h) * q_len + qi) * D;
                const uint64_t q_base = out_base;

                for (uint64_t d = 0; d < D; ++d) {
                    out[out_base + d] = 0.0f;
                }

                if (seq_len == 0) {
                    continue;
                }

                float max_score = 0.0f;
                float denom = 0.0f;
                int first = 1;

                for (uint64_t j = 0; j < seq_len; ++j) {
                    const uint64_t logical_block = j / block_size;
                    if (logical_block >= max_blocks) {
                        break;
                    }

                    const uint64_t slot = j % block_size;
                    const int32_t phys_block_i =
                        block_table[b * max_blocks + logical_block];

                    if (phys_block_i < 0 ||
                        (uint64_t)phys_block_i >= num_blocks) {
                        continue;
                    }

                    const uint64_t phys_block = (uint64_t)phys_block_i;
                    const uint64_t kv_base =
                        (((phys_block * Hkv + kvh) * block_size) + slot) * D;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += q[q_base + d] * k_cache[kv_base + d];
                    }
                    const float score = dot * scale;

                    if (first) {
                        max_score = score;
                        denom = 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            out[out_base + d] = v_cache[kv_base + d];
                        }
                        first = 0;
                    } else if (score > max_score) {
                        const float alpha = expf(max_score - score);
                        denom = denom * alpha + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            out[out_base + d] =
                                out[out_base + d] * alpha +
                                v_cache[kv_base + d];
                        }
                        max_score = score;
                    } else {
                        const float weight = expf(score - max_score);
                        denom += weight;
                        for (uint64_t d = 0; d < D; ++d) {
                            out[out_base + d] +=
                                weight * v_cache[kv_base + d];
                        }
                    }
                }

                if (first) {
                    for (uint64_t d = 0; d < D; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                } else {
                    const float inv_denom = 1.0f / denom;
                    for (uint64_t d = 0; d < D; ++d) {
                        out[out_base + d] *= inv_denom;
                    }
                }
            }
        }
    }
}
