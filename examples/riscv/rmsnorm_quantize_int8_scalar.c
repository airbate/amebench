#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const float *weight = (const float *)inputs[1].data;
    float *normalized = (float *)outputs[0].data;
    int8_t *quantized = (int8_t *)outputs[1].data;
    float *scales = (float *)outputs[2].data;
    uint64_t rows = inputs[0].shape[0], columns = inputs[0].shape[1];
    uint64_t row, column;
    for (row = 0; row < rows; ++row) {
        float sum = 0.0f, maximum = 0.0f, scale;
        for (column = 0; column < columns; ++column) {
            float value = x[row * columns + column];
            sum += value * value;
        }
        for (column = 0; column < columns; ++column) {
            float value = x[row * columns + column] / sqrtf(sum / (float)columns + 1.0e-6f) * weight[column];
            float magnitude = fabsf(value);
            normalized[row * columns + column] = value;
            if (magnitude > maximum) maximum = magnitude;
        }
        scale = maximum == 0.0f ? 1.0f : maximum / 127.0f;
        scales[row] = scale;
        for (column = 0; column < columns; ++column) {
            float rounded = nearbyintf(normalized[row * columns + column] / scale);
            if (rounded > 127.0f) rounded = 127.0f;
            if (rounded < -128.0f) rounded = -128.0f;
            quantized[row * columns + column] = (int8_t)rounded;
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
