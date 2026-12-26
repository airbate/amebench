#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static void normalize_rope(
    const float *x, const float *weight, const float *cosine, const float *sine,
    const int32_t *positions, float *out, uint64_t batches, uint64_t tokens,
    uint64_t heads, uint64_t width
) {
    uint64_t b, s, h, d;
    uint64_t half = width / 2;
    for (b = 0; b < batches; ++b) {
        for (s = 0; s < tokens; ++s) {
            uint64_t position = (uint64_t)positions[b * tokens + s];
            for (h = 0; h < heads; ++h) {
                uint64_t base = ((b * tokens + s) * heads + h) * width;
                float sum = 0.0f;
                float inverse;
                for (d = 0; d < width; ++d) {
                    float value = x[base + d];
                    sum += value * value;
                }
                inverse = 1.0f / sqrtf(sum / (float)width + 1.0e-6f);
                for (d = 0; d < half; ++d) {
                    float first = x[base + d] * inverse * weight[d];
                    float second = x[base + half + d] * inverse * weight[half + d];
                    float c = cosine[position * half + d];
                    float sn = sine[position * half + d];
                    out[base + d] = first * c - second * sn;
                    out[base + half + d] = second * c + first * sn;
                }
            }
        }
    }
}

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const int32_t *positions = (const int32_t *)inputs[6].data;
    normalize_rope(
        (const float *)inputs[0].data, (const float *)inputs[2].data,
        (const float *)inputs[4].data, (const float *)inputs[5].data, positions,
        (float *)outputs[0].data, inputs[0].shape[0], inputs[0].shape[1],
        inputs[0].shape[2], inputs[0].shape[3]
    );
    normalize_rope(
        (const float *)inputs[1].data, (const float *)inputs[3].data,
        (const float *)inputs[4].data, (const float *)inputs[5].data, positions,
        (float *)outputs[1].data, inputs[1].shape[0], inputs[1].shape[1],
        inputs[1].shape[2], inputs[1].shape[3]
    );
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
