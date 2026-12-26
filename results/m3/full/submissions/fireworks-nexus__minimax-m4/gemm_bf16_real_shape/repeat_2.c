#include "amebench_abi.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#define AMEBENCH_RVV 1
#else
#define AMEBENCH_RVV 0
#endif

#if AMEBENCH_RVV

static inline void gemm_rvv_4rows(const float *restrict a,
                                  const float *restrict b,
                                  float *restrict out,
                                  size_t K, size_t N, size_t i)
{
    const float *a0 = a + i * K;
    const float *a1 = a0 + K;
    const float *a2 = a1 + K;
    const float *a3 = a2 + K;

    float *o0 = out + i * N;
    float *o1 = o0 + N;
    float *o2 = o1 + N;
    float *o3 = o2 + N;

    size_t j = 0;
    while (j < N) {
        const size_t vl = __riscv_vsetvl_e32m2(N - j);

        vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t c2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t c3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

        const float *bk = b + j;
        for (size_t k = 0; k < K; ++k) {
            const vfloat32m2_t bv = __riscv_vle32_v_f32m2(bk, vl);
            c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], bv, vl);
            c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], bv, vl);
            c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], bv, vl);
            c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], bv, vl);
            bk += N;
        }

        __riscv_vse32_v_f32m2(o0 + j, c0, vl);
        __riscv_vse32_v_f32m2(o1 + j, c1, vl);
        __riscv_vse32_v_f32m2(o2 + j, c2, vl);
        __riscv_vse32_v_f32m2(o3 + j, c3, vl);
        j += vl;
    }
}

static inline void gemm_rvv_1row(const float *restrict a,
                                 const float *restrict b,
                                 float *restrict out,
                                 size_t K, size_t N, size_t i)
{
    const float *ai = a + i * K;
    float *oi = out + i * N;

    size_t j = 0;
    while (j < N) {
        const size_t vl = __riscv_vsetvl_e32m2(N - j);
        vfloat32m2_t c = __riscv_vfmv_v_f_f32m2(0.0f, vl);

        const float *bk = b + j;
        for (size_t k = 0; k < K; ++k) {
            const vfloat32m2_t bv = __riscv_vle32_v_f32m2(bk, vl);
            c = __riscv_vfmacc_vf_f32m2(c, ai[k], bv, vl);
            bk += N;
        }

        __riscv_vse32_v_f32m2(oi + j, c, vl);
        j += vl;
    }
}

static void gemm_rvv(const float *restrict a, const float *restrict b,
                     float *restrict out, size_t M, size_t K, size_t N)
{
    size_t i = 0;
    for (; M - i >= 4; i += 4) {
        gemm_rvv_4rows(a, b, out, K, N, i);
    }
    for (; i < M; ++i) {
        gemm_rvv_1row(a, b, out, K, N, i);
    }
}

#else

static inline void gemm_scalar_4x4(const float *restrict a,
                                   const float *restrict b,
                                   float *restrict out,
                                   size_t K, size_t N, size_t i, size_t j)
{
    const float *a0 = a + i * K;
    const float *a1 = a0 + K;
    const float *a2 = a1 + K;
    const float *a3 = a2 + K;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const float *bk = b + j;
    for (size_t k = 0; k < K; ++k) {
        const float x0 = a0[k];
        const float x1 = a1[k];
        const float x2 = a2[k];
        const float x3 = a3[k];
        const float y0 = bk[0];
        const float y1 = bk[1];
        const float y2 = bk[2];
        const float y3 = bk[3];

        c00 += x0 * y0;
        c01 += x0 * y1;
        c02 += x0 * y2;
        c03 += x0 * y3;

        c10 += x1 * y0;
        c11 += x1 * y1;
        c12 += x1 * y2;
        c13 += x1 * y3;

        c20 += x2 * y0;
        c21 += x2 * y1;
        c22 += x2 * y2;
        c23 += x2 * y3;

        c30 += x3 * y0;
        c31 += x3 * y1;
        c32 += x3 * y2;
        c33 += x3 * y3;

        bk += N;
    }

    float *o = out + i * N + j;
    o[0] = c00;
    o[1] = c01;
    o[2] = c02;
    o[3] = c03;
    o += N;
    o[0] = c10;
    o[1] = c11;
    o[2] = c12;
    o[3] = c13;
    o += N;
    o[0] = c20;
    o[1] = c21;
    o[2] = c22;
    o[3] = c23;
    o += N;
    o[0] = c30;
    o[1] = c31;
    o[2] = c32;
    o[3] = c33;
}

static inline void gemm_scalar_4x1(const float *restrict a,
                                   const float *restrict b,
                                   float *restrict out,
                                   size_t K, size_t N, size_t i, size_t j)
{
    const float *a0 = a + i * K;
    const float *a1 = a0 + K;
    const float *a2 = a1 + K;
    const float *a3 = a2 + K;

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    const float *bk = b + j;
    for (size_t k = 0; k < K; ++k) {
        const float y = bk[0];
        c0 += a0[k] * y;
        c1 += a1[k] * y;
        c2 += a2[k] * y;
        c3 += a3[k] * y;
        bk += N;
    }

    float *o = out + i * N + j;
    o[0] = c0;
    o[N] = c1;
    o[2 * N] = c2;
    o[3 * N] = c3;
}

static inline void gemm_scalar_1x4(const float *restrict a,
                                   const float *restrict b,
                                   float *restrict out,
                                   size_t K, size_t N, size_t i, size_t j)
{
    const float *ai = a + i * K;

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    const float *bk = b + j;
    for (size_t k = 0; k < K; ++k) {
        const float x = ai[k];
        c0 += x * bk[0];
        c1 += x * bk[1];
        c2 += x * bk[2];
        c3 += x * bk[3];
        bk += N;
    }

    float *o = out + i * N + j;
    o[0] = c0;
    o[1] = c1;
    o[2] = c2;
    o[3] = c3;
}

static inline void gemm_scalar_1x1(const float *restrict a,
                                   const float *restrict b,
                                   float *restrict out,
                                   size_t K, size_t N, size_t i, size_t j)
{
    const float *ai = a + i * K;
    const float *bk = b + j;

    float c = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        c += ai[k] * bk[0];
        bk += N;
    }

    out[i * N + j] = c;
}

static void gemm_scalar(const float *restrict a, const float *restrict b,
                        float *restrict out, size_t M, size_t K, size_t N)
{
    size_t i = 0;
    for (; M - i >= 4; i += 4) {
        size_t j = 0;
        for (; N - j >= 4; j += 4) {
            gemm_scalar_4x4(a, b, out, K, N, i, j);
        }
        for (; j < N; ++j) {
            gemm_scalar_4x1(a, b, out, K, N, i, j);
        }
    }

    for (; i < M; ++i) {
        size_t j = 0;
        for (; N - j >= 4; j += 4) {
            gemm_scalar_1x4(a, b, out, K, N, i, j);
        }
        for (; j < N; ++j) {
            gemm_scalar_1x1(a, b, out, K, N, i, j);
        }
    }
}

#endif

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;

    const size_t M = (size_t)inputs[0].shape[0];
    const size_t K = (size_t)inputs[0].shape[1];
    const size_t N = (size_t)inputs[1].shape[1];

#if AMEBENCH_RVV
    gemm_rvv(a, b, out, M, K, N);
#else
    gemm_scalar(a, b, out, M, K, N);
#endif
}
