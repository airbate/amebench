#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t Tq = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];
    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t Tk = inputs[1].shape[2];
    const uint64_t group_size = H / Hkv;
    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t hkv = h / group_size;

            for (uint64_t i = 0; i < Tq; ++i) {
                const size_t q_row =
                    (size_t)(((b * H + h) * Tq + i) * D);
                float *out_row = out + q_row;
                uint64_t context = i + 1;
                if (context > Tk) {
                    context = Tk;
                }

                for (uint64_t d = 0; d < D; ++d) {
                    out_row[d] = 0.0f;
                }

                if (context == 0) {
                    continue;
                }

                float running_max = 0.0f;
                float running_sum = 0.0f;

                for (uint64_t j = 0; j < context; ++j) {
                    const size_t kv_row =
                        (size_t)(((b * Hkv + hkv) * Tk + j) * D);
                    const float *k_row = k + kv_row;
                    const float *v_row = v + kv_row;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += q[q_row + d] * k_row[d];
                    }
                    const float score = dot * scale;

                    if (j == 0) {
                        running_max = score;
                        running_sum = 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            out_row[d] = v_row[d];
                        }
                    } else if (score > running_max) {
                        const float correction = expf(running_max - score);
                        running_sum = running_sum * correction + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            out_row[d] = out_row[d] * correction + v_row[d];
                        }
                        running_max = score;
                    } else {
                        const float weight = expf(score - running_max);
                        running_sum += weight;
                        for (uint64_t d = 0; d < D; ++d) {
                            out_row[d] += weight * v_row[d];
                        }
                    }
                }

                const float inv_sum = 1.0f / running_sum;
                for (uint64_t d = 0; d < D; ++d) {
                    out_row[d] *= inv_sum;
                }
            }
        }
    }
}
