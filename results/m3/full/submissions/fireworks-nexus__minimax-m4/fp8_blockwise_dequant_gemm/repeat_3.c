#include "amebench_abi.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline float fp8_bits_to_float(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline float fp8_e4m3fn_decode(uint8_t code)
{
    const uint32_t sign = ((uint32_t)code & 0x80u) << 24;
    const uint32_t exponent = ((uint32_t)code >> 3) & 0x0fu;
    const uint32_t mantissa = (uint32_t)code & 0x07u;

    if (exponent == 0u) {
        if (mantissa == 0u)
            return fp8_bits_to_float(sign);

        {
            const float value = (float)mantissa * (1.0f / 512.0f);
            return sign != 0u ? -value : value;
        }
    }

    if (exponent == 15u && mantissa == 7u)
        return fp8_bits_to_float(sign | 0x7fc00000u);

    return fp8_bits_to_float(sign |
                              ((exponent + 120u) << 23) |
                              (mantissa << 20));
}

static int checked_mul_size(size_t x, size_t y, size_t *result)
{
    const size_t max_size = (size_t)-1;

    if (x != 0u && y > max_size / x)
        return 0;

    *result = x * y;
    return 1;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *a_tensor = &inputs[0];
    const AmebenchTensor *b_tensor = &inputs[1];
    const AmebenchTensor *a_scale_tensor = &inputs[2];
    const AmebenchTensor *b_scale_tensor = &inputs[3];

    const size_t m = (size_t)a_tensor->shape[0];
    const size_t k = (size_t)a_tensor->shape[1];
    const size_t n = (size_t)b_tensor->shape[1];

    const uint8_t *a = (const uint8_t *)a_tensor->data;
    const uint8_t *b = (const uint8_t *)b_tensor->data;
    const float *a_scales = (const float *)a_scale_tensor->data;
    const float *b_scales = (const float *)b_scale_tensor->data;
    float *out = (float *)outputs[0].data;

    const size_t a_scale_stride = (size_t)a_scale_tensor->shape[1];
    const size_t b_scale_stride = (size_t)b_scale_tensor->shape[1];

    if (m == 0u || n == 0u)
        return;

    if (k == 0u) {
        for (size_t i = 0u; i < m; ++i) {
            float *out_row = out + i * n;
            for (size_t j = 0u; j < n; ++j)
                out_row[j] = 0.0f;
        }
        return;
    }

    size_t b_elements = 0u;
    float *b_values = NULL;

    if (checked_mul_size(k, n, &b_elements) &&
        b_elements <= ((size_t)-1) / sizeof(float)) {
        b_values = (float *)malloc(b_elements * sizeof(float));
    }

    if (b_values != NULL) {
        for (size_t p = 0u; p < k; ++p) {
            const uint8_t *b_row = b + p * n;
            float *b_value_row = b_values + p * n;
            const float *b_scale_row =
                b_scales + (p >> 7) * b_scale_stride;

            for (size_t j = 0u; j < n; ++j)
                b_value_row[j] =
                    fp8_e4m3fn_decode(b_row[j]) * b_scale_row[j >> 7];
        }

        for (size_t i = 0u; i < m; ++i) {
            float *out_row = out + i * n;
            const uint8_t *a_row = a + i * k;
            const float *a_scale_row =
                a_scales + (i >> 7) * a_scale_stride;

            for (size_t j = 0u; j < n; ++j)
                out_row[j] = 0.0f;

            for (size_t p = 0u; p < k; ++p) {
                const float a_value =
                    fp8_e4m3fn_decode(a_row[p]) * a_scale_row[p >> 7];
                const float *b_value_row = b_values + p * n;

                for (size_t j = 0u; j < n; ++j)
                    out_row[j] += a_value * b_value_row[j];
            }
        }

        free(b_values);
        return;
    }

    for (size_t i = 0u; i < m; ++i) {
        const uint8_t *a_row = a + i * k;
        const float *a_scale_row =
            a_scales + (i >> 7) * a_scale_stride;

        for (size_t j = 0u; j < n; ++j) {
            float acc = 0.0f;

            for (size_t p = 0u; p < k; ++p) {
                const float a_value =
                    fp8_e4m3fn_decode(a_row[p]) * a_scale_row[p >> 7];
                const float b_value =
                    fp8_e4m3fn_decode(b[p * n + j]) *
                    b_scales[(p >> 7) * b_scale_stride + (j >> 7)];

                acc += a_value * b_value;
            }

            out[i * n + j] = acc;
        }
    }
}
