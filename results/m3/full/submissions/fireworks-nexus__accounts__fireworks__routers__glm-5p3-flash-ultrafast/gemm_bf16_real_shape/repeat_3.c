#include "amebench_abi.h"

#include <stddef.h>
#include <stdint.h>

/*
 * General BF16 GEMM:  out[M,N] = A[M,K] * B[K,N]
 *
 * A and B hold RNE-quantized bfloat16 values stored in float32 containers,
 * so each element is read directly as a float. Every product is formed and
 * reduced in float32 and the result is stored as float32, matching the
 * declared precision contract. All loop bounds come from the runtime tensor
 * shapes, so arbitrary M/K/N -- including K/N tails that are not multiples
 * of any tile size -- take the same code path; nothing is specialized to a
 * fixed public shape.
 *
 * Each output element reduces over k in a plain sequential sweep, keeping
 * the FP32 accumulation deterministic.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *a = &inputs[0];
    const AmebenchTensor *b = &inputs[1];
    AmebenchTensor *o = &outputs[0];

    if (a == NULL || b == NULL || o == NULL ||
        a->data == NULL || b->data == NULL || o->data == NULL) {
        return;
    }

    float *op = (float *)o->data;

    /* Zero the entire output buffer first so the result is fully defined
     * (and stays zero for degenerate shapes such as K == 0 or M == 0). */
    for (uint64_t i = 0; i < o->size; ++i) {
        op[i] = 0.0f;
    }

    if (a->ndim != 2 || b->ndim != 2 || o->ndim != 2 ||
        a->itemsize != 4 || b->itemsize != 4 || o->itemsize != 4) {
        return;
    }

    const uint64_t M  = a->shape[0];
    const uint64_t Ka = a->shape[1];
    const uint64_t Kb = b->shape[0];
    const uint64_t N  = b->shape[1];

    /* The contract guarantees Ka == Kb; clamping keeps every read in
     * bounds even if the metadata ever disagreed. */
    const uint64_t K = (Ka < Kb) ? Ka : Kb;

    if (o->size < M * N) {
        return; /* Inconsistent output metadata; leave the zeroed buffer. */
    }

    const float *ap = (const float *)a->data;
    const float *bp = (const float *)b->data;
    float *restrict out = op;

    /* i-k-j order: the inner loop streams a contiguous row of B and a
     * contiguous row of out. This is cache friendly and auto-vectorizable
     * while preserving the sequential-over-k reduction order for every
     * output element. */
    for (uint64_t m = 0; m < M; ++m) {
        const float *arow = ap + m * Ka;
        float *orow = out + m * N;
        for (uint64_t k = 0; k < K; ++k) {
            const float aval = arow[k];
            const float *brow = bp + k * N;
            for (uint64_t n = 0; n < N; ++n) {
                orow[n] += aval * brow[n];
            }
        }
    }
}
