#include "amebench_abi.h"

static inline float decode_e4m3fn(uint8_t x)
{
    const uint32_t sign = ((uint32_t)x & 0x80u) << 24;
    const uint32_t exponent = ((uint32_t)x >> 3) & 0x0fu;
    const uint32_t mantissa = (uint32_t)x & 0x07u;
    union {
        uint32_t u;
        float f;
    } value;

    if (exponent == 0u) {
        const float magnitude = (float)mantissa * 0x1p-9f;
        return (x & 0x80u) ? -magnitude : magnitude;
    }

    if (exponent == 15u && mantissa == 7u) {
        value.u = sign | 0x7fc00000u;
        return value.f;
    }

    value.u = sign | ((exponent + 120u) << 23) | (mantissa << 20);
    return value.f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const uint8_t *a = (const uint8_t *)inputs[0].data;
    const uint8_t *b = (const uint8_t *)inputs[1].data;
    const float *a_scales = (const float *)inputs[2].data;
    const float *b_scales = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t m = inputs[0].shape[0];
    const uint64_t k_dim = inputs[0].shape[1];
    const uint64_t n = inputs[1].shape[1];
    const uint64_t a_scale_cols = inputs[2].shape[1];
    const uint64_t b_scale_cols = inputs[3].shape[1];

    for (uint64_t i = 0; i < m; ++i) {
        const uint64_t a_scale_row = (i >> 7) * a_scale_cols;

        for (uint64_t j = 0; j < n; ++j) {
            float acc = 0.0f;

            for (uint64_t k = 0; k < k_dim; ++k) {
                const uint64_t k_block = k >> 7;
                const float a_value =
                    decode_e4m3fn(a[i * k_dim + k]) *
                    a_scales[a_scale_row + k_block];
                const float b_value =
                    decode_e4m3fn(b[k * n + j]) *
                    b_scales[k_block * b_scale_cols + (j >> 7)];

                acc += a_value * b_value;
            }

            out[i * n + j] = acc;
        }
    }
}
