#include "amebench_abi.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__riscv_vector) && defined(__riscv_flen) && (__riscv_flen >= 32)
#include <riscv_vector.h>
#define AME_HAVE_RVV 1
#else
#define AME_HAVE_RVV 0
#endif

static void gemm_scalar(const float *restrict a, const float *restrict b,
                        float *restrict out, size_t M, size_t K, size_t N)
{
    for (size_t m = 0; m < M; ++m) {
        float *c = out + m * N;
        const float *ar = a + m * K;
        const float *bp = b;

        for (size_t n = 0; n < N; ++n) {
            c[n] = 0.0f;
        }

        for (size_t k = 0; k < K; ++k) {
            const float av = ar[k];
            for (size_t n = 0; n < N; ++n) {
                c[n] = __builtin_fmaf(av, bp[n], c[n]);
            }
            bp += N;
        }
    }
}

#if AME_HAVE_RVV

static inline void gemm_rvv_row1(const float *restrict arow,
                                 const float *restrict b,
                                 float *restrict crow,
                                 size_t K, size_t N, size_t n0, size_t vl)
{
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    const float *ap = arow;
    const float *bp = b + n0;

    for (size_t k = 0; k < K; ++k) {
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(bp, vl);
        acc = __riscv_vfmacc_vf_f32m2(acc, *ap, bv, vl);
        ++ap;
        bp += N;
    }

    __riscv_vse32_v_f32m2(crow + n0, acc, vl);
}

static inline void gemm_rvv_rows4(const float *restrict a,
                                  const float *restrict b,
                                  float *restrict out,
                                  size_t m0, size_t K, size_t N,
                                  size_t n0, size_t vl)
{
    const float *a0 = a + (m0 + 0) * K;
    const float *a1 = a + (m0 + 1) * K;
    const float *a2 = a + (m0 + 2) * K;
    const float *a3 = a + (m0 + 3) * K;

    vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t c2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t c3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

    const float *bp = b + n0;

    for (size_t k = 0; k < K; ++k) {
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], bv, vl);
        c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], bv, vl);
        c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], bv, vl);
        c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], bv, vl);
        bp += N;
    }

    __riscv_vse32_v_f32m2(out + (m0 + 0) * N + n0, c0, vl);
    __riscv_vse32_v_f32m2(out + (m0 + 1) * N + n0, c1, vl);
    __riscv_vse32_v_f32m2(out + (m0 + 2) * N + n0, c2, vl);
    __riscv_vse32_v_f32m2(out + (m0 + 3) * N + n0, c3, vl);
}

static void gemm_rvv(const float *restrict a, const float *restrict b,
                     float *restrict out, size_t M, size_t K, size_t N)
{
    size_t n0 = 0;

    while (n0 < N) {
        const size_t vl = __riscv_vsetvl_e32m2(N - n0);
        size_t m0 = 0;

        for (; M - m0 >= 4; m0 += 4) {
            gemm_rvv_rows4(a, b, out, m0, K, N, n0, vl);
        }

        for (; m0 < M; ++m0) {
            gemm_rvv_row1(a + m0 * K, b, out + m0 * N, K, N, n0, vl);
        }

        n0 += vl;
    }
}

#endif

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *ta = &inputs[0];
    const AmebenchTensor *tb = &inputs[1];
    AmebenchTensor *to = &outputs[0];

    const size_t M = (size_t)ta->shape[0];
    const size_t K = (size_t)ta->shape[1];
    const size_t N = (size_t)tb->shape[1];

    const float *a = (const float *)ta->data;
    const float *b = (const float *)tb->data;
    float *out = (float *)to->data;

    if (M == 0 || N == 0) {
        return;
    }

    if (K == 0) {
        const size_t total = M * N;
        for (size_t i = 0; i < total; ++i) {
            out[i] = 0.0f;
        }
        return;
    }

#if AME_HAVE_RVV
    gemm_rvv(a, b, out, M, K, N);
#else
    gemm_scalar(a, b, out, M, K, N);
#endif
}
