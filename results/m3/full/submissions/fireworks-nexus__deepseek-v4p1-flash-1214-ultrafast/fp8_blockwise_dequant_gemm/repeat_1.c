#include "amebench_abi.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

static const float E4M3_EXP2[16] = {
    0.0f,
    0.015625f,
    0.03125f,
    0.0625f,
    0.125f,
    0.25f,
    0.5f,
    1.0f,
    2.0f,
    4.0f,
    8.0f,
    16.0f,
    32.0f,
    64.0f,
    128.0f,
    256.0f
};

static inline float decode_e4m3fn(uint8_t x) {
    unsigned sign = (unsigned)(x >> 7);
    unsigned exp = (unsigned)((x >> 3) & 0x0Fu);
    unsigned mant = (unsigned)(x & 0x07u);
    float v;

    if (exp == 0u) {
        v = (float)mant * 0.001953125f; /* mantissa * 2^-9 */
    } else if (exp == 15u && mant == 7u) {
        v = NAN;
    } else {
        v = (1.0f + (float)mant * 0.125f) * E4M3_EXP2[exp];
    }

    return sign ? -v : v;
}

static void gemm_on_the_fly(const uint8_t *a,
                            const uint8_t *b,
                            const float *a_scales,
                            const float *b_scales,
                            float *out,
                            size_t M,
                            size_t K,
                            size_t N,
                            size_t a_scale_cols,
                            size_t b_scale_cols) {
    for (size_t i = 0; i < M; ++i) {
        size_t ib = i >> 7;
        const uint8_t *a_row = a + i * K;
        float *out_row = out + i * N;

        for (size_t j = 0; j < N; ++j) {
            size_t jb = j >> 7;
            float sum = 0.0f;

            for (size_t k = 0; k < K; ++k) {
                size_t kb = k >> 7;
                float sa = a_scales[ib * a_scale_cols + kb];
                float sb = b_scales[kb * b_scale_cols + jb];
                float da = decode_e4m3fn(a_row[k]) * sa;
                float db = decode_e4m3fn(b[k * N + j]) * sb;
                sum += da * db;
            }

            out_row[j] = sum;
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const uint8_t *a = (const uint8_t *)inputs[0].data;
    const uint8_t *b = (const uint8_t *)inputs[1].data;
    const float *a_scales = (const float *)inputs[2].data;
    const float *b_scales = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    size_t M = (size_t)inputs[0].shape[0];
    size_t K = (size_t)inputs[0].shape[1];
    size_t N = (size_t)inputs[1].shape[1];
    size_t a_scale_cols = (size_t)inputs[2].shape[1];
    size_t b_scale_cols = (size_t)inputs[3].shape[1];

    if (M == 0 || N == 0) {
        return;
    }

    if (K == 0) {
        size_t total_out = M * N;
        for (size_t idx = 0; idx < total_out; ++idx) {
            out[idx] = 0.0f;
        }
        return;
    }

    size_t total_a = M * K;
    size_t total_b = K * N;

    float *a_dec = (float *)malloc(total_a * sizeof(float));
    float *b_dec = (float *)malloc(total_b * sizeof(float));

    if (a_dec == NULL || b_dec == NULL) {
        free(a_dec);
        free(b_dec);
        gemm_on_the_fly(a, b, a_scales, b_scales, out,
                        M, K, N, a_scale_cols, b_scale_cols);
        return;
    }

    for (size_t i = 0; i < M; ++i) {
        size_t ib = i >> 7;
        const uint8_t *a_row = a + i * K;
        float *a_dec_row = a_dec + i * K;

        for (size_t k = 0; k < K; ++k) {
            size_t kb = k >> 7;
            float scale = a_scales[ib * a_scale_cols + kb];
            a_dec_row[k] = decode_e4m3fn(a_row[k]) * scale;
        }
    }

    for (size_t k = 0; k < K; ++k) {
        size_t kb = k >> 7;
        const uint8_t *b_row = b + k * N;
        float *b_dec_row = b_dec + k * N;

        for (size_t j = 0; j < N; ++j) {
            size_t jb = j >> 7;
            float scale = b_scales[kb * b_scale_cols + jb];
            b_dec_row[j] = decode_e4m3fn(b_row[j]) * scale;
        }
    }

    size_t total_out = M * N;
    for (size_t idx = 0; idx < total_out; ++idx) {
        out[idx] = 0.0f;
    }

    for (size_t i = 0; i < M; ++i) {
        const float *a_dec_row = a_dec + i * K;
        float *out_row = out + i * N;

        for (size_t k = 0; k < K; ++k) {
            float aik = a_dec_row[k];
            const float *b_dec_row = b_dec + k * N;

            for (size_t j = 0; j < N; ++j) {
                out_row[j] += aik * b_dec_row[j];
            }
        }
    }

    free(a_dec);
    free(b_dec);
}
