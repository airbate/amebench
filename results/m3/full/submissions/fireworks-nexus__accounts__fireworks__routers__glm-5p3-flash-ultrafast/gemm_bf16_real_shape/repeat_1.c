/*
 * amebench submission: gemm_bf16_real_shape
 *
 * General BF16 GEMM:  out[M,N] = A[M,K] * B[K,N]
 *
 * Numerical contract:
 *   - A and B hold bfloat16 values that were RNE-quantized upstream and are
 *     stored in float32 containers, so each element is read directly as a
 *     float; no re-quantization is needed or performed here.
 *   - Every product is formed in FP32 and the full K reduction accumulates
 *     in FP32; the result is written as FP32.
 *
 * Shape contract:
 *   - M, K, N come from the runtime tensor descriptors. There is no
 *     fixed-shape specialization anywhere: K/N tails that are not multiples
 *     of any tile size (e.g. K = 130, N = 7) are just ordinary loop bounds
 *     handled by the scalar tail loops.
 *
 * Implementation notes:
 *   - Loop order (i, k, j): for each output row, zero the FP32 accumulator
 *     row, then stream A's row against consecutive contiguous rows of B,
 *     updating the accumulator row in place. This keeps B rows and the
 *     accumulator row cache-friendly, gives a fixed, deterministic
 *     accumulation order (k = 0 .. K-1), and the inner j loop unrolls by 4
 *     with an exact tail so arbitrary N is handled without padding.
 *   - Pure scalar C: no RVV intrinsics, no libm, no shape or value
 *     hard-coding, inputs never mutated, output never aliased to input.
 */

#include "amebench_abi.h"

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *ta = &inputs[0];  /* a:   [M, K], bf16 in fp32 containers */
    const AmebenchTensor *tb = &inputs[1];  /* b:   [K, N], bf16 in fp32 containers */
    AmebenchTensor       *to = &outputs[0]; /* out: [M, N], fp32                    */

    /* Defensive guards; never trigger for contract-valid inputs. */
    if (!ta || !tb || !to || !ta->data || !tb->data || !to->data)
        return;
    if (ta->ndim < 2 || tb->ndim < 2)
        return;
    if (ta->itemsize != 4 || tb->itemsize != 4 || to->itemsize != 4)
        return;

    const float *restrict a = (const float *)ta->data;
    const float *restrict b = (const float *)tb->data;
    float       *restrict o = (float *)to->data;

    const uint64_t M = ta->shape[0];
    const uint64_t K = ta->shape[1];        /* consistent with tb->shape[0] */
    const uint64_t N = tb->shape[1];

    for (uint64_t i = 0; i < M; ++i) {
        const float *restrict arow = a + (size_t)i * (size_t)K;
        float *restrict       orow = o + (size_t)i * (size_t)N;

        /* Zero this row's FP32 accumulators before the K reduction. */
        for (uint64_t j = 0; j < N; ++j)
            orow[j] = 0.0f;

        for (uint64_t k = 0; k < K; ++k) {
            const float       av   = arow[k];   /* bf16 value as fp32 */
            const float *restrict brow = b + (size_t)k * (size_t)N;

            /* FP32 multiply, FP32 accumulate, for every k. */
            uint64_t j = 0;
            for (; j + 4 <= N; j += 4) {
                orow[j + 0] += av * brow[j + 0];
                orow[j + 1] += av * brow[j + 1];
                orow[j + 2] += av * brow[j + 2];
                orow[j + 3] += av * brow[j + 3];
            }
            for (; j < N; ++j)
                orow[j] += av * brow[j];
        }
    }
}
