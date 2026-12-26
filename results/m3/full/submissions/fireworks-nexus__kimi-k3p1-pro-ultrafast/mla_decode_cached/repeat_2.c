#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float mla_dot(const float *a, const float *b, uint64_t width)
{
    float sum = 0.0f;
    for (uint64_t d = 0; d < width; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *lengths_tensor = &inputs[3];

    const float *q = (const float *)q_tensor->data;
    const float *k_cache = (const float *)k_tensor->data;
    const float *v_cache = (const float *)v_tensor->data;
    const int32_t *sequence_lengths = (const int32_t *)lengths_tensor->data;
    float *out = (float *)outputs[0].data;

    const uint64_t batch = q_tensor->shape[0];
    const uint64_t heads = q_tensor->shape[1];
    const uint64_t queries = q_tensor->shape[2];
    const uint64_t qk_width = q_tensor->shape[3];
    const uint64_t cache_length = k_tensor->shape[1];
    const uint64_t value_width = v_tensor->shape[3];

    const float scale = 1.0f / sqrtf((float)qk_width);
    float *scores = NULL;
    if (cache_length != 0) {
        scores = (float *)malloc((size_t)cache_length * sizeof(float));
    }

    for (uint64_t b = 0; b < batch; ++b) {
        uint64_t length = 0;
        if (sequence_lengths[b] > 0) {
            length = (uint64_t)sequence_lengths[b];
            if (length > cache_length) {
                length = cache_length;
            }
        }

        for (uint64_t h = 0; h < heads; ++h) {
            for (uint64_t m = 0; m < queries; ++m) {
                const uint64_t q_offset =
                    ((b * heads + h) * queries + m) * qk_width;
                const uint64_t out_offset =
                    ((b * heads + h) * queries + m) * value_width;
                const float *query = q + q_offset;
                float *result = out + out_offset;

                for (uint64_t d = 0; d < value_width; ++d) {
                    result[d] = 0.0f;
                }
                if (length == 0) {
                    continue;
                }

                float max_score = -INFINITY;
                for (uint64_t t = 0; t < length; ++t) {
                    const uint64_t k_offset =
                        ((b * cache_length + t) * heads + h) * qk_width;
                    const float score =
                        mla_dot(query, k_cache + k_offset, qk_width) * scale;
                    if (scores != NULL) {
                        scores[t] = score;
                    }
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                float denominator = 0.0f;
                for (uint64_t t = 0; t < length; ++t) {
                    float score;
                    if (scores != NULL) {
                        score = scores[t];
                    } else {
                        const uint64_t k_offset =
                            ((b * cache_length + t) * heads + h) * qk_width;
                        score = mla_dot(query, k_cache + k_offset, qk_width) *
                                scale;
                    }

                    const float weight = expf(score - max_score);
                    denominator += weight;

                    const uint64_t v_offset =
                        ((b * cache_length + t) * heads + h) * value_width;
                    const float *value = v_cache + v_offset;
                    for (uint64_t d = 0; d < value_width; ++d) {
                        result[d] += weight * value[d];
                    }
                }

                for (uint64_t d = 0; d < value_width; ++d) {
                    result[d] /= denominator;
                }
            }
        }
    }

    free(scores);
}
