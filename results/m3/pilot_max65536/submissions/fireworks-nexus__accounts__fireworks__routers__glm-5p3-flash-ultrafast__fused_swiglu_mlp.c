/*
 * amebench kernel: fused_swiglu_mlp
 *
 *   g   = x @ gate          (B x K)(K x N) -> B x N   FP32 accumulation
 *   u   = x @ up            (B x K)(K x N) -> B x N   FP32 accumulation
 *   a   = silu(g) * u       elementwise               FP32 intermediates
 *   out = a @ down          (B x N)(N x M) -> B x M   FP32 accumulation
 *
 * bfloat16 inputs are RNE-quantized values stored in float32 containers
 * (itemsize == 4), so reading them as float is exact. All accumulation and
 * elementwise math is performed in FP32 per the precision lock. Shapes are
 * taken from the runtime tensor metadata; leading dimensions of x/out are
 * flattened so batched 2D inputs also work.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdlib.h>

/* Numerically stable logistic sigmoid: never overflows for finite v. */
static float sigmoidf_stable(float v)
{
    if (v >= 0.0f) {
        return 1.0f / (1.0f + expf(-v));
    } else {
        float e = expf(v);
        return e / (1.0f + e);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *xt = &inputs[0]; /* x   : [..., K] bf16-as-fp32 */
    const AmebenchTensor *gt = &inputs[1]; /* gate : [K, N] bf16-as-fp32 */
    const AmebenchTensor *ut = &inputs[2]; /* up   : [K, N] bf16-as-fp32 */
    const AmebenchTensor *dt = &inputs[3]; /* down : [N, M] bf16-as-fp32 */
    AmebenchTensor *ot = &outputs[0];      /* out  : [..., M] float32    */

    if (xt->ndim == 0 || gt->ndim == 0 || dt->ndim == 0) {
        return;
    }

    const float *x  = (const float *)xt->data;
    const float *Wg = (const float *)gt->data;
    const float *Wu = (const float *)ut->data;
    const float *Wd = (const float *)dt->data;
    float       *out = (float *)ot->data;

    const uint64_t K = xt->shape[xt->ndim - 1]; /* reduction for gate/up  */
    const uint64_t B = (K != 0) ? (xt->size / K) : 0; /* flattened rows   */
    const uint64_t N = gt->shape[gt->ndim - 1]; /* intermediate width     */
    const uint64_t M = dt->shape[dt->ndim - 1]; /* output width           */

    if (B == 0 || K == 0 || N == 0 || M == 0) {
        return; /* empty tensor: nothing to compute */
    }

    const uint64_t bn = B * N;

    float *g = (float *)malloc((size_t)bn * sizeof(float));
    float *u = (float *)malloc((size_t)bn * sizeof(float));
    float *a = (float *)malloc((size_t)bn * sizeof(float));
    if (!g || !u || !a) {
        free(g);
        free(u);
        free(a);
        return;
    }

    /* Fused gate/up projections: g = x @ gate, u = x @ up (FP32 accum). */
    for (uint64_t b = 0; b < B; ++b) {
        const float *xrow = x + (size_t)b * (size_t)K;
        float *grow = g + (size_t)b * (size_t)N;
        float *urow = u + (size_t)b * (size_t)N;

        for (uint64_t n = 0; n < N; ++n) {
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint64_t k = 0; k < K; ++k) {
                const float xk = xrow[k];
                acc_g += xk * Wg[(size_t)k * (size_t)N + (size_t)n];
                acc_u += xk * Wu[(size_t)k * (size_t)N + (size_t)n];
            }
            grow[n] = acc_g;
            urow[n] = acc_u;
        }
    }

    /* a = silu(g) * u, keeping FP32 intermediates. */
    for (uint64_t i = 0; i < bn; ++i) {
        const float gv = g[i];
        a[i] = (gv * sigmoidf_stable(gv)) * u[i];
    }

    /* Down projection: out = a @ down (FP32 accumulation). */
    for (uint64_t b = 0; b < B; ++b) {
        const float *arow = a + (size_t)b * (size_t)N;
        float *orow = out + (size_t)b * (size_t)M;

        for (uint64_t m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (uint64_t n = 0; n < N; ++n) {
                acc += arow[n] * Wd[(size_t)n * (size_t)M + (size_t)m];
            }
            orow[m] = acc;
        }
    }

    free(g);
    free(u);
    free(a);
}
