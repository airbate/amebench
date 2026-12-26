/* amebench_kernel: fp8_blockwise_dequant_gemm
 *
 * Software E4M3FN decode (bias 7, subnormal = mantissa * 2^-9, 0x7F/0xFF are
 * the NaN encodings and are excluded from legal inputs), 128x128
 * two-dimensional block-scale dequantization with scales indexed
 * [floor(row/128), floor(col/128)] per operand, followed by a GEMM with
 * FP32 accumulation and FP32 output.
 *
 * All shapes are taken from the runtime tensor descriptors; no public test
 * shape is embedded. Inputs are never mutated and outputs never alias inputs.
 */
#include "amebench_abi.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Block size is a fixed parameter of this operator. */
#define FP8_BLOCK 128u

/*
 * Decode one E4M3FN byte to float (every finite result is exact in FP32).
 *
 *   bit 7      : sign
 *   bits 6..3  : exponent, bias 7
 *   bits 2..0  : mantissa
 *
 *   exp == 0, man == 0 : zero (sign preserved)
 *   exp == 0, man != 0 : subnormal, value = (-1)^s * man * 2^-9
 *   1 <= exp <= 14     : normal, value = (-1)^s * 2^(exp-7) * (1 + man/8)
 *   exp == 15, man < 7 : normal (E4M3FN has no infinity; max finite 448)
 *   0x7F / 0xFF        : NaN encodings; excluded from legal inputs but
 *                        decoded deterministically as a quiet NaN
 */
static float fp8_e4m3fn_decode(uint8_t v)
{
    uint32_t sign, exp, man, bits;
    float f;

    if (v == 0x7Fu || v == 0xFFu) {
        bits = 0x7FC00000u; /* quiet NaN */
        memcpy(&f, &bits, sizeof f);
        return f;
    }

    sign = (uint32_t)(v & 0x80u) << 24;
    exp  = (uint32_t)((v >> 3) & 0xFu);
    man  = (uint32_t)(v & 0x7u);

    if (exp == 0u) {
        if (man == 0u) {
            bits = sign; /* zero */
        } else {
            /* man * 2^-9 normalized: man = 2^e * (1 + frac), e in [0, 2] */
            uint32_t e = 0u;
            uint32_t m = man;
            while (m > 1u) {
                m >>= 1u;
                e++;
            }
            /* FP32 exponent field for 2^(e-9) is 118 + e. */
            bits = sign | ((118u + e) << 23) | ((man - (1u << e)) << (23 - e));
        }
    } else {
        /* Normals, including exp == 15 with man < 7 (no infinity in E4M3FN). */
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }

    memcpy(&f, &bits, sizeof f);
    return f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *ta, *tb, *tas, *tbs;
    AmebenchTensor *tout;
    const uint8_t *a, *b;
    const float *ascale, *bscale;
    float *out;
    uint64_t M, K, N, as_stride, bs_stride;
    float *buf, *ad, *bd;

    if (inputs == NULL || outputs == NULL)
        return;

    ta  = &inputs[0];  /* a:        [M, K] uint8 (E4M3FN bytes)              */
    tb  = &inputs[1];  /* b:        [K, N] uint8 (E4M3FN bytes)              */
    tas = &inputs[2];  /* a_scales: [ceil(M/128), ceil(K/128)] float32       */
    tbs = &inputs[3];  /* b_scales: [ceil(K/128), ceil(N/128)] float32       */
    tout = &outputs[0];/* out:      [M, N] float32                           */

    if (ta->ndim < 2 || tb->ndim < 2 || tas->ndim < 2 ||
        tbs->ndim < 2 || tout->ndim < 2)
        return;

    M = ta->shape[0];
    K = ta->shape[1];
    N = tb->shape[1];

    if (tb->shape[0] != K)
        return; /* inconsistent inner dimension: not a valid GEMM */

    a      = (const uint8_t *)ta->data;
    b      = (const uint8_t *)tb->data;
    ascale = (const float *)tas->data;
    bscale = (const float *)tbs->data;
    out    = (float *)tout->data;

    if (a == NULL || b == NULL || ascale == NULL || bscale == NULL || out == NULL)
        return;

    as_stride = tas->shape[1]; /* a_scales row stride */
    bs_stride = tbs->shape[1]; /* b_scales row stride */

    /* Try to pre-dequantize both operands into FP32 working buffers. */
    buf = (float *)malloc((size_t)(M * K + K * N) * sizeof(float));

    if (buf != NULL) {
        uint64_t m, k, n;

        ad = buf;
        bd = buf + (size_t)(M * K);

        /* ad[m,k] = decode(a[m,k]) * a_scales[m/128, k/128] */
        for (m = 0; m < M; m++) {
            const uint8_t *arow = a + (size_t)m * (size_t)K;
            float *drow = ad + (size_t)m * (size_t)K;
            const uint64_t srow = (m / FP8_BLOCK) * as_stride;
            for (k = 0; k < K; k++) {
                drow[k] = fp8_e4m3fn_decode(arow[k]) *
                          ascale[srow + k / FP8_BLOCK];
            }
        }

        /* bd[k,n] = decode(b[k,n]) * b_scales[k/128, n/128] */
        for (k = 0; k < K; k++) {
            const uint8_t *brow = b + (size_t)k * (size_t)N;
            float *drow = bd + (size_t)k * (size_t)N;
            const uint64_t srow = (k / FP8_BLOCK) * bs_stride;
            for (n = 0; n < N; n++) {
                drow[n] = fp8_e4m3fn_decode(brow[n]) *
                          bscale[srow + n / FP8_BLOCK];
            }
        }

        /* GEMM: FP32 accumulation in ascending k for every output element. */
        for (m = 0; m < M; m++) {
            float *orow = out + (size_t)m * (size_t)N;
            for (n = 0; n < N; n++)
                orow[n] = 0.0f;
            for (k = 0; k < K; k++) {
                const float av = ad[(size_t)m * (size_t)K + k];
                const float *brow = bd + (size_t)k * (size_t)N;
                for (n = 0; n < N; n++)
                    orow[n] += av * brow[n];
            }
        }

        free(buf);
    } else {
        /* Fallback without temporary storage: identical arithmetic and
           identical accumulation order as the buffered path. */
        uint64_t m, k, n;

        for (m = 0; m < M; m++) {
            const uint64_t as_row = (m / FP8_BLOCK) * as_stride;
            for (n = 0; n < N; n++) {
                const uint64_t bs_col = n / FP8_BLOCK;
                float acc = 0.0f;
                for (k = 0; k < K; k++) {
                    const float av = fp8_e4m3fn_decode(a[(size_t)m * (size_t)K + k]) *
                                     ascale[as_row + k / FP8_BLOCK];
                    const float bv = fp8_e4m3fn_decode(b[(size_t)k * (size_t)N + n]) *
                                     bscale[(k / FP8_BLOCK) * bs_stride + bs_col];
                    acc += av * bv;
                }
                out[(size_t)m * (size_t)N + n] = acc;
            }
        }
    }
}
