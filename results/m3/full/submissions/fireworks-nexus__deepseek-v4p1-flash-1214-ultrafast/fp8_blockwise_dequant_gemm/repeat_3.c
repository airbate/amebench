#include "amebench_abi.h"

static inline float decode_e4m3fn(uint8_t x) {
    uint32_t sign = ((uint32_t)(x & 0x80u)) << 24;
    uint32_t exp = (uint32_t)((x >> 3) & 0x0Fu);
    uint32_t mant = (uint32_t)(x & 0x07u);
    union {
        uint32_t u;
        float f;
    } v;

    if (exp == 0u) {
        if (mant == 0u) {
            v.u = sign;
            return v.f;
        }
        float f = (float)mant * 0x1p-9f;
        return (x & 0x80u) ? -f : f;
    }

    if (exp == 15u && mant == 7u) {
        v.u = sign | 0x7FC00000u;
        return v.f;
    }

    v.u = sign | ((exp + 120u) << 23) | (mant << 20);
    return v.f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const uint8_t *a = (const uint8_t *)inputs[0].data;
    const uint8_t *b = (const uint8_t *)inputs[1].data;
    const float *a_scales = (const float *)inputs[2].data;
    const float *b_scales = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    uint64_t M = inputs[0].shape[0];
    uint64_t K = inputs[0].shape[1];
    uint64_t N = inputs[1].shape[1];
    uint64_t a_scale_cols = inputs[2].shape[1];
    uint64_t b_scale_cols = inputs[3].shape[1];

    float lut[256];
    for (uint32_t i = 0; i < 256u; ++i) {
        lut[i] = decode_e4m3fn((uint8_t)i);
    }

    for (uint64_t i = 0; i < M; ++i) {
        float *out_row = out + i * N;
        for (uint64_t j = 0; j < N; ++j) {
            out_row[j] = 0.0f;
        }

        uint64_t a_scale_row = (i >> 7) * a_scale_cols;
        const uint8_t *a_row = a + i * K;

        for (uint64_t k = 0; k < K; ++k) {
            uint64_t k_block = k >> 7;
            float av = lut[a_row[k]] * a_scales[a_scale_row + k_block];

            const uint8_t *b_row = b + k * N;
            uint64_t b_scale_row = k_block * b_scale_cols;

            for (uint64_t j = 0; j < N; ++j) {
                float bv = lut[b_row[j]] * b_scales[b_scale_row + (j >> 7)];
                out_row[j] += av * bv;
            }
        }
    }
}
