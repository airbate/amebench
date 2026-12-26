#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static inline float f32_mul(float a, float b)
{
    volatile float r = a * b;
    return r;
}

static inline int8_t quantize_rne_s8(float value, float scale)
{
    float q = value / scale;

    if (q != q) {
        return 0;
    }
    if (q >= 127.0f) {
        return 127;
    }
    if (q <= -128.0f) {
        return -128;
    }

    float lower = floorf(q);
    float midpoint = lower + 0.5f;
    int rounded = (int)lower;

    if (q > midpoint || (q == midpoint && (rounded % 2) != 0)) {
        ++rounded;
    }

    if (rounded > 127) {
        rounded = 127;
    }
    if (rounded < -128) {
        rounded = -128;
    }

    return (int8_t)rounded;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *x = (const float *)inputs[0].data;
    const float *weight = (const float *)inputs[1].data;
    float *normalized = (float *)outputs[0].data;
    int8_t *quantized = (int8_t *)outputs[1].data;
    float *scales = (float *)outputs[2].data;

    const uint64_t hidden = inputs[1].size;
    if (hidden == 0) {
        return;
    }

    const uint64_t rows = inputs[0].size / hidden;
    const float hidden_f = (float)hidden;

    for (uint64_t row = 0; row < rows; ++row) {
        const float *x_row = x + row * hidden;
        float *normalized_row = normalized + row * hidden;
        int8_t *quantized_row = quantized + row * hidden;

        volatile float sum = 0.0f;
        for (uint64_t j = 0; j < hidden; ++j) {
            sum = sum + f32_mul(x_row[j], x_row[j]);
        }

        const float mean_square = sum / hidden_f;
        const float rms = sqrtf(mean_square + 1.0e-6f);
        const float inv_rms = 1.0f / rms;

        float max_abs = 0.0f;
        for (uint64_t j = 0; j < hidden; ++j) {
            const float value = f32_mul(f32_mul(x_row[j], inv_rms), weight[j]);
            normalized_row[j] = value;

            const float magnitude = fabsf(value);
            if (magnitude > max_abs || magnitude != magnitude) {
                max_abs = magnitude;
            }
        }

        const float scale = (max_abs == 0.0f) ? 1.0f : max_abs / 127.0f;
        scales[row] = scale;

        for (uint64_t j = 0; j < hidden; ++j) {
            quantized_row[j] = quantize_rne_s8(normalized_row[j], scale);
        }
    }
}
