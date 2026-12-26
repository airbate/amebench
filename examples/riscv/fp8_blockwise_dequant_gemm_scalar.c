#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static float decode_e4m3fn(uint8_t byte) {
    unsigned exponent = (byte >> 3) & 15u;
    unsigned mantissa = byte & 7u;
    float magnitude;
    if (exponent == 0) {
        magnitude = (float)mantissa * 0x1p-9f;
    } else {
        magnitude = (1.0f + (float)mantissa / 8.0f) * exp2f((float)exponent - 7.0f);
    }
    return (byte & 0x80u) ? -magnitude : magnitude;
}

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const uint8_t *a = (const uint8_t *)inputs[0].data;
    const uint8_t *b = (const uint8_t *)inputs[1].data;
    const float *a_scales = (const float *)inputs[2].data;
    const float *b_scales = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;
    uint64_t m = inputs[0].shape[0], k = inputs[0].shape[1], n = inputs[1].shape[1];
    uint64_t a_scale_columns = inputs[2].shape[1], b_scale_columns = inputs[3].shape[1];
    uint64_t row, column, inner;
    for (row = 0; row < m; ++row) {
        for (column = 0; column < n; ++column) {
            float sum = 0.0f, compensation = 0.0f;
            for (inner = 0; inner < k; ++inner) {
                float av = decode_e4m3fn(a[row * k + inner]) *
                    a_scales[(row / 128) * a_scale_columns + inner / 128];
                float bv = decode_e4m3fn(b[inner * n + column]) *
                    b_scales[(inner / 128) * b_scale_columns + column / 128];
                float product = av * bv;
                float corrected = product - compensation;
                float next = sum + corrected;
                compensation = (next - sum) - corrected;
                sum = next;
            }
            out[row * n + column] = sum;
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
