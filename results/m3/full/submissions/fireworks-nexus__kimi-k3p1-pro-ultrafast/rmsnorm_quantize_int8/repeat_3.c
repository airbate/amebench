#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static int32_t rne_saturate_int8(float value)
{
    float magnitude = fabsf(value);
    float lower = floorf(magnitude);
    float fraction = magnitude - lower;
    int32_t rounded = (int32_t)lower;

    if (fraction > 0.5f ||
        (fraction == 0.5f && (rounded & 1) != 0)) {
        ++rounded;
    }

    if (value < 0.0f) {
        rounded = -rounded;
    }
    if (rounded > 127) {
        return 127;
    }
    if (rounded < -128) {
        return -128;
    }
    return rounded;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *x = (const float *)inputs[0].data;
    const float *weight = (const float *)inputs[1].data;
    float *normalized = (float *)outputs[0].data;
    int8_t *quantized = (int8_t *)outputs[1].data;
    float *scales = (float *)outputs[2].data;

    const uint64_t rows = inputs[0].shape[0];
    const uint64_t cols = inputs[0].shape[1];

    if (cols == 0) {
        for (uint64_t row = 0; row < rows; ++row) {
            scales[row] = 1.0f;
        }
        return;
    }

    for (uint64_t row = 0; row < rows; ++row) {
        const uint64_t row_offset = row * cols;
        float sum_squares = 0.0f;

        for (uint64_t col = 0; col < cols; ++col) {
            const float value = x[row_offset + col];
            const float square = value * value;
            sum_squares += square;
        }

        const float mean_square = sum_squares / (float)cols;
        const float rms = sqrtf(mean_square + 1.0e-6f);
        float max_abs = 0.0f;

        for (uint64_t col = 0; col < cols; ++col) {
            const uint64_t index = row_offset + col;
            const float value = (x[index] / rms) * weight[col];
            const float magnitude = fabsf(value);
            normalized[index] = value;
            if (magnitude > max_abs) {
                max_abs = magnitude;
            }
        }

        const float scale = (max_abs == 0.0f)
                                ? 1.0f
                                : max_abs / 127.0f;
        scales[row] = scale;

        for (uint64_t col = 0; col < cols; ++col) {
            const uint64_t index = row_offset + col;
            const float quotient = normalized[index] / scale;
            quantized[index] = (int8_t)rne_saturate_int8(quotient);
        }
    }
}
