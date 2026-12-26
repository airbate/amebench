/*
 * amebench submission: gemm_bf16_real_shape (general track)
 *
 * out[M,N] = sum_k A[M,K](k) * B[K,N](k)
 *
 * Numerical contract:
 *   - A and B hold bfloat16 values stored as RNE-quantized float32
 *     containers (itemsize == 4); they are read as floats, bit-exactly.
 *   - Every K product is formed and accumulated in FP32, in ascending-k
 *     order; the result is stored as FP32.
 *   - No shape is specialized: M, K, N (including non-tile-multiple K/N
 *     tails) are taken from the runtime tensor descriptors.
 */

#include "amebench_abi.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Load one bfloat16 element. The declared ABI stores bf16 as quantized
 * values in float32 containers. A packed 2-byte bf16 layout is also
 * accepted defensively: bf16 widens to fp32 by shifting into the high half.
 */
static inline float ame_load_bf16(const void *data, uint64_t itemsize, size_t idx)
{
    if (itemsize == 4) {
        float v;
        memcpy(&v, (const unsigned char *)data + idx * 4u, sizeof v);
        return v;
    } else if (itemsize == 2) {
        uint16_t h;
        uint32_t w;
        float v;
        memcpy(&h, (const unsigned char *)data + idx * 2u, sizeof h);
        w = (uint32_t)h << 16;
        memcpy(&v, &w, sizeof v);
        return v;
    }
    return 0.0f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *ta;
    const AmebenchTensor *tb;
    const AmebenchTensor *to;
    uint64_t m, ka, kb, n, k;
    size_t M, N, K, i, j, kk;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    ta = &inputs[0];  /* A: M x K, bfloat16 */
    tb = &inputs[1];  /* B: K x N, bfloat16 */
    to = &outputs[0]; /* out: M x N, float32 */

    if (ta == NULL || tb == NULL || to == NULL ||
        ta->data == NULL || tb->data == NULL || to->data == NULL ||
        ta->shape == NULL || tb->shape == NULL || to->shape == NULL) {
        return;
    }

    /* Runtime dimensions; 1-D operands are treated as row/column vectors. */
    m  = (ta->ndim >= 1) ? ta->shape[0] : 1;
    ka = (ta->ndim >= 2) ? ta->shape[1] : 1;
    kb = (tb->ndim >= 1) ? tb->shape[0] : 1;
    n  = (tb->ndim >= 2) ? tb->shape[1] : 1;

    /* Valid GEMM inputs have ka == kb; the clamp only guards a malformed
     * descriptor against out-of-bounds reads. */
    k = (ka < kb) ? ka : kb;

    M = (size_t)m;
    N = (size_t)n;
    K = (size_t)k;

    if (to->itemsize != 4) {
        return; /* Output is declared float32; nothing sensible otherwise. */
    }

    if (ta->itemsize == 4 && tb->itemsize == 4) {
        /* Declared layout: bf16 values in float32 containers. */
        const float *restrict A = (const float *)ta->data;
        const float *restrict B = (const float *)tb->data;
        float *restrict O = (float *)to->data;

        for (i = 0; i < M; ++i) {
            const size_t arow = i * (size_t)ka; /* A row stride is K */
            for (j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (kk = 0; kk < K; ++kk) {
                    acc += A[arow + kk] * B[kk * N + j];
                }
                O[i * N + j] = acc; /* FP32 accumulation, ascending k */
            }
        }
    } else {
        /* Defensive generic path (e.g. packed 2-byte bf16 containers). */
        float *restrict O = (float *)to->data;

        for (i = 0; i < M; ++i) {
            const size_t arow = i * (size_t)ka;
            for (j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (kk = 0; kk < K; ++kk) {
                    acc += ame_load_bf16(ta->data, ta->itemsize, arow + kk) *
                           ame_load_bf16(tb->data, tb->itemsize, kk * N + j);
                }
                O[i * N + j] = acc;
            }
        }
    }
}
