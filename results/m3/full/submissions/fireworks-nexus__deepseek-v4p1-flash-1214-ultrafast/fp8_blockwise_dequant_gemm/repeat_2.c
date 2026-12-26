#include "amebench_abi.h"
#include <math.h>

static inline float decode_e4m3fn(uint8_t x) {
    const uint32_t sign = (uint32_t)(x & 0x80u) << 24;
    const uint32_t e = (uint32_t)((x >> 3) & 0x0Fu);
    const uint32_t m = (uint32_t)(x & 0x07u);

    if ((x & 0x7Fu) == 0x7Fu) {
        return NAN;
    }

    if (e == 0u) {
        const float v = (float)m * (1.0f / 512.0f);
        return (x & 0x80u) ? -v : v;
    }

    union {
        uint32_t u;
        float f;
    } bits;
    bits.u = sign | ((e + 120u) << 23) | (m << 20);
    return bits.f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const uint8_t *a = (const uint8_t *)inputs[0].data;
    const uint8_t *b = (const uint8_t *)inputs[1].data;
    const float *a_scales = (const float *)inputs[2].data;
    const float *b_scales = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t M = inputs[0].shape[0];
    const uint64_t K = inputs[0].shape[1];
    const uint64_t N = inputs[1].shape[1];
    const uint64_t a_scale_cols = inputs[2].shape[1];
    const uint64_t b_scale_cols = inputs[3].shape[1];

    for (uint64_t i = 0; i < M; ++i) {
        const uint64_t a_scale_row = (i >> 7) * a_scale_cols;
        for (uint64_t j = 0; j < N; ++j) {
            const uint64_t b_scale_col = j >> 7;
            float acc = 0.0f;

            for (uint64_t k = 0; k < K; ++k) {
                const uint64_t kb = k >> 7;

                const float av =
                    decode_e4m3fn(a[i * K + k]) *
                    a_scales[a_scale_row + kb];

                const float bv =
                    decode_e4m3fn(b[k * N + j]) *
                    b_scales[kb * b_scale_cols + b_scale_col];

                acc += av * bv;
            }

            out[i * N + j] = acc;
        }
    }
}
