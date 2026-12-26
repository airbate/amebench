/*
 * amebench submission: fused_swiglu_mlp
 *
 * Implements the Qwen3-style SwiGLU MLP block:
 *
 *     h_gate = x @ gate              (FP32 accumulation)
 *     h_up   = x @ up                (FP32 accumulation)
 *     act    = silu(h_gate) * h_up   (FP32 intermediates)
 *     out    = act @ down            (FP32 accumulation, FP32 output)
 *
 * where silu(v) = v / (1 + exp(-v)) is evaluated in FP32.
 *
 * bfloat16 tensors hold RNE-quantized values in float32 containers, so
 * elements are read directly as floats. All dimensions (tokens M, hidden
 * H, intermediate I, output features N) are taken from the runtime tensor
 * metadata; no public shape, seed, or value is hard-coded. The kernel is
 * deterministic, never mutates inputs, and writes only the output tensor.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* Intermediate dims up to this size use a stack scratch buffer; larger
 * intermediate dims fall back to malloc. */
#define AME_SWIGLU_STACK_I 512

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_t    = &inputs[0];  /* [M, H] bfloat16 */
    const AmebenchTensor *gate_t = &inputs[1];  /* [H, I] bfloat16 */
    const AmebenchTensor *up_t   = &inputs[2];  /* [H, I] bfloat16 */
    const AmebenchTensor *down_t = &inputs[3];  /* [I, N] bfloat16 */
    AmebenchTensor *out_t        = &outputs[0]; /* [M, N] float32  */

    if (!x_t || !gate_t || !up_t || !down_t || !out_t ||
        !x_t->data || !gate_t->data || !up_t->data || !down_t->data ||
        !out_t->data ||
        x_t->ndim != 2 || gate_t->ndim != 2 || up_t->ndim != 2 ||
        down_t->ndim != 2 || out_t->ndim != 2) {
        return;
    }

    const uint64_t M = x_t->shape[0];    /* tokens / rows of x */
    const uint64_t H = x_t->shape[1];    /* hidden dimension   */
    const uint64_t I = gate_t->shape[1]; /* intermediate width */
    const uint64_t N = down_t->shape[1]; /* output features    */

    const float *x    = (const float *)x_t->data;
    const float *gate = (const float *)gate_t->data;
    const float *up   = (const float *)up_t->data;
    const float *down = (const float *)down_t->data;
    float *out        = (float *)out_t->data;

    /* Per-row scratch: gate projection, up projection, activated product. */
    float stack_scratch[3 * AME_SWIGLU_STACK_I];
    float *scratch = stack_scratch;
    if (I > AME_SWIGLU_STACK_I) {
        scratch = (float *)malloc((size_t)3 * (size_t)I * sizeof(float));
        if (!scratch) {
            return;
        }
    }
    float *h_gate = scratch;
    float *h_up   = scratch + I;
    float *act    = scratch + 2 * I;

    for (uint64_t i = 0; i < M; ++i) {
        const float *xrow = x + (size_t)i * (size_t)H;
        float *orow = out + (size_t)i * (size_t)N;

        /* Fused gate and up projections for this row, FP32 accumulation. */
        for (uint64_t j = 0; j < I; ++j) {
            h_gate[j] = 0.0f;
            h_up[j] = 0.0f;
        }
        for (uint64_t k = 0; k < H; ++k) {
            const float xv = xrow[k];
            const float *g = gate + (size_t)k * (size_t)I;
            const float *u = up + (size_t)k * (size_t)I;
            for (uint64_t j = 0; j < I; ++j) {
                h_gate[j] += xv * g[j];
                h_up[j] += xv * u[j];
            }
        }

        /* SiLU(gate) * up, kept in FP32. */
        for (uint64_t j = 0; j < I; ++j) {
            const float g = h_gate[j];
            const float s = g / (1.0f + expf(-g)); /* silu(g) */
            act[j] = s * h_up[j];
        }

        /* Down projection, FP32 accumulation. */
        for (uint64_t j = 0; j < N; ++j) {
            orow[j] = 0.0f;
        }
        for (uint64_t k = 0; k < I; ++k) {
            const float a = act[k];
            const float *d = down + (size_t)k * (size_t)N;
            for (uint64_t j = 0; j < N; ++j) {
                orow[j] += a * d[j];
            }
        }
    }

    if (scratch != stack_scratch) {
        free(scratch);
    }
}
