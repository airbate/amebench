#include "amebench_abi.h"

#include <stdint.h>
#include <stdlib.h>

/*
 * fp8_blockwise_dequant_gemm
 *
 * Pipeline (per the task contract):
 *   1. Software E4M3FN decode: bias 7, subnormals = mantissa * 2^-9,
 *      0x7f / 0xff are the NaN encodings (excluded from legal inputs).
 *      Every E4M3FN finite value is exactly representable in FP32.
 *   2. Two-dimensional 128x128 blockwise dequantization: positive FP32
 *      scales indexed [floor(row/128), floor(col/128)] for each operand.
 *   3. FP32 GEMM accumulation over the contraction dimension, FP32 output.
 *
 * Runtime shapes (never hard-coded):
 *   a        [M, K]                 uint8
 *   b        [K, N]                 uint8
 *   a_scales [ceil(M/128), ceil(K/128)] float32
 *   b_scales [ceil(K/128), ceil(N/128)] float32
 *   out      [M, N]                 float32
 */

#define FP8_BLOCK_SIZE ((uint64_t)128)
#define FP8_E4M3_BIAS ((uint32_t)7)

/* Exact E4M3FN -> FP32 software decode. */
static float fp8_e4m3fn_decode(uint8_t v)
{
    /* 0x7f / 0xff are the E4M3FN NaN encodings. They are excluded from
     * legal inputs; should one appear anyway, propagate a deterministic
     * quiet NaN rather than a garbage value. */
    if ((v & 0x7fu) == 0x7fu) {
        union { uint32_t bits; float f; } nan_word;
        nan_word.bits = 0x7fc00000u;
        return nan_word.f;
    }

    const uint32_t sign = (uint32_t)(v & 0x80u) << 24; /* -> FP32 bit 31 */
    const uint32_t e = (uint32_t)((v >> 3) & 0x0fu);
    const uint32_t m = (uint32_t)(v & 0x07u);

    if (e == 0u) {
        /* Zero and subnormals: (-1)^s * m * 2^-9. Exact in FP32. */
        const float sub = (float)m * (1.0f / 512.0f); /* m * 2^-9 */
        return (sign != 0u) ? -sub : sub;
    }

    /* Normals: 2^(e - bias) * (1 + m/8). These map bit-exactly onto FP32:
     * exponent field e + (127 - 7), mantissa field m << 20. The largest
     * finite encoding (0x7e / 0xfe) yields 448.0f; there is no infinity
     * in E4M3FN. */
    union { uint32_t bits; float f; } word;
    word.bits = sign | ((e + (127u - FP8_E4M3_BIAS)) << 23) | (m << 20);
    return word.f;
}

/* Dimension accessor with a defensive fallback for degenerate ndim. */
static uint64_t fp8_dim(const AmebenchTensor *t, uint64_t d, uint64_t fallback)
{
    return (t->ndim > d) ? t->shape[d] : fallback;
}

/* Overflow-safe FP32 buffer allocation; NULL when impossible. */
static float *fp8_alloc_f32(uint64_t count)
{
    if (count == 0u || count > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return NULL;
    }
    return (float *)malloc((size_t)count * sizeof(float));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *ta  = &inputs[0];  /* a        [M, K]                     u8  */
    const AmebenchTensor *tb  = &inputs[1];  /* b        [K, N]                     u8  */
    const AmebenchTensor *tas = &inputs[2];  /* a_scales [ceil(M/128), ceil(K/128)] f32  */
    const AmebenchTensor *tbs = &inputs[3];  /* b_scales [ceil(K/128), ceil(N/128)] f32  */
    AmebenchTensor *tout      = &outputs[0]; /* out      [M, N]                     f32 */

    const uint8_t *a = (const uint8_t *)ta->data;
    const uint8_t *b = (const uint8_t *)tb->data;
    const float *a_scales = (const float *)tas->data;
    const float *b_scales = (const float *)tbs->data;
    float *out = (float *)tout->data;

    const uint64_t M  = fp8_dim(ta, 0, 0u);
    const uint64_t Ka = fp8_dim(ta, 1, 1u);
    const uint64_t Kb = fp8_dim(tb, 0, 1u);
    const uint64_t N  = fp8_dim(tb, 1, 1u);
    const uint64_t K  = (Ka < Kb) ? Ka : Kb; /* contraction dimension */

    /* Row strides of the contiguous scale grids (== ceil(K/128), ceil(N/128)). */
    const uint64_t as_cols = fp8_dim(tas, 1, 1u);
    const uint64_t bs_cols = fp8_dim(tbs, 1, 1u);

    const uint64_t BS = FP8_BLOCK_SIZE;

    if (out == NULL || M == 0u || N == 0u) {
        return; /* no output elements */
    }

    /* Zero-fill the output / accumulators. */
    for (uint64_t idx = 0; idx < M * N; ++idx) {
        out[idx] = 0.0f;
    }
    if (K == 0u) {
        return; /* empty contraction: out stays zero */
    }

    /* Preferred path: dequantize both operands once into FP32 buffers.
     * The tensor sizes double as a consistency (and wrap) check. */
    float *adq = NULL;
    float *bdq = NULL;
    if (ta->size == M * Ka && tb->size == Kb * N) {
        adq = fp8_alloc_f32(M * Ka);
        bdq = fp8_alloc_f32(Kb * N);
    }

    if (adq != NULL && bdq != NULL) {
        /* Dequantize A [M, K]: scale index [i/128, k/128]. Handles
         * non-integral block tails (last block smaller than 128). */
        for (uint64_t i = 0; i < M; ++i) {
            const uint64_t srow = (i / BS) * as_cols;
            const uint8_t *src = a + (size_t)(i * Ka);
            float *dst = adq + (size_t)(i * Ka);
            for (uint64_t k = 0; k < Ka; ++k) {
                dst[k] = fp8_e4m3fn_decode(src[k]) * a_scales[srow + k / BS];
            }
        }
        /* Dequantize B [K, N]: scale index [k/128, j/128]. */
        for (uint64_t k = 0; k < Kb; ++k) {
            const uint64_t srow = (k / BS) * bs_cols;
            const uint8_t *src = b + (size_t)(k * N);
            float *dst = bdq + (size_t)(k * N);
            for (uint64_t j = 0; j < N; ++j) {
                dst[j] = fp8_e4m3fn_decode(src[j]) * b_scales[srow + j / BS];
            }
        }
        /* FP32 GEMM accumulation; each output element sums over k in
         * increasing order (i-k-j loop order keeps row-major access
         * sequential while preserving the k-order accumulation). */
        for (uint64_t i = 0; i < M; ++i) {
            float *orow = out + (size_t)(i * N);
            const float *arow = adq + (size_t)(i * Ka);
            for (uint64_t k = 0; k < K; ++k) {
                const float av = arow[k];
                const float *brow = bdq + (size_t)(k * N);
                for (uint64_t j = 0; j < N; ++j) {
                    orow[j] += av * brow[j];
                }
            }
        }
    } else {
        /* Fallback without dynamic buffers: identical operand grouping
         * ((decode * scale) per operand, rounded to FP32) and identical
         * k-order accumulation, so results match the preferred path. */
        for (uint64_t i = 0; i < M; ++i) {
            const uint64_t as_row = (i / BS) * as_cols;
            for (uint64_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (uint64_t k = 0; k < K; ++k) {
                    const float av = fp8_e4m3fn_decode(a[i * Ka + k]) *
                                     a_scales[as_row + k / BS];
                    const float bv = fp8_e4m3fn_decode(b[k * N + j]) *
                                     b_scales[(k / BS) * bs_cols + j / BS];
                    acc += av * bv;
                }
                out[i * N + j] = acc;
            }
        }
    }

    free(adq);
    free(bdq);
}
