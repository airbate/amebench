/*
 * amebench submission: qk_rmsnorm_rope (general track)
 *
 * Semantics (per the task precision lock):
 *   - q, k and the separate norm weights are BF16 values delivered in float32
 *     containers; cos/sin are FP32; positions are int32 row indices.
 *   - For every (batch b, seq s, head h):
 *       1. Reduce exactly head_dim elements in FP32:
 *            inv_rms = 1 / sqrt(sum(x_i^2) / head_dim + eps),  eps = 1e-6
 *       2. Apply the norm with its own weight:
 *            y_i = x_i * inv_rms * w_i
 *       3. Position-indexed rotate-half RoPE on pairs (i, i + D/2) using the
 *          FP32 cos/sin rows selected by positions[b, s]:
 *            out[i]       = y[i]       * c - y[i + D/2] * s
 *            out[i + D/2] = y[i + D/2] * c + y[i]       * s
 *   - Q and K are normalized with independent weights; RoPE shares the same
 *     cos/sin tables. Everything after the BF16 loads is FP32; outputs are
 *     FP32. positions[b, s] is a pure row index into cos/sin.
 *
 * All dimensions are read from the runtime tensor metadata; nothing about the
 * public shapes is baked in. Inputs are never written, outputs never alias
 * inputs, and the result is deterministic.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

static void norm_and_rope_head(const float *restrict x,
                               float *restrict y,
                               const float *restrict w,
                               const float *restrict cos_row,
                               const float *restrict sin_row,
                               uint64_t dim) {
    const uint64_t half = dim / 2;
    const float eps = 1.0e-06f;
    float ssq = 0.0f;
    float inv_rms;
    uint64_t i;

    /* FP32 reduction over exactly head_dim elements. */
    for (i = 0; i < dim; ++i) {
        const float v = x[i];
        ssq += v * v;
    }

    inv_rms = 1.0f / sqrtf(ssq / (float)dim + eps);

    /* RMSNorm with the per-Q/K weight (FP32 intermediate). */
    for (i = 0; i < dim; ++i) {
        y[i] = x[i] * inv_rms * w[i];
    }

    /* Rotate-half RoPE on pairs (i, i + dim/2) with FP32 cos/sin. */
    for (i = 0; i < half; ++i) {
        const float c = cos_row[i];
        const float s = sin_row[i];
        const float a = y[i];
        const float b2 = y[i + half];
        y[i] = a * c - b2 * s;
        y[i + half] = b2 * c + a * s;
    }
    /* If dim were odd (not a valid RoPE configuration), the final element
       already holds its normalized value from the loop above. */
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *q_t = &inputs[0];
    const AmebenchTensor *k_t = &inputs[1];
    const AmebenchTensor *qw_t = &inputs[2];
    const AmebenchTensor *kw_t = &inputs[3];
    const AmebenchTensor *cos_t = &inputs[4];
    const AmebenchTensor *sin_t = &inputs[5];
    const AmebenchTensor *pos_t = &inputs[6];

    const AmebenchTensor *qo_t = &outputs[0];
    const AmebenchTensor *ko_t = &outputs[1];

    const float *restrict q = (const float *)q_t->data;
    const float *restrict k = (const float *)k_t->data;
    const float *restrict qw = (const float *)qw_t->data;
    const float *restrict kw = (const float *)kw_t->data;
    const float *restrict cos_data = (const float *)cos_t->data;
    const float *restrict sin_data = (const float *)sin_t->data;
    const int32_t *restrict pos_data = (const int32_t *)pos_t->data;

    float *restrict q_out = (float *)qo_t->data;
    float *restrict k_out = (float *)ko_t->data;

    uint64_t batch, seq, heads_q, heads_k, dim_q, dim_k;
    uint64_t cos_stride, sin_stride;
    uint64_t b, s, h;

    /* The op is defined on [batch, seq, heads, head_dim] tensors. */
    if (q_t->ndim != 4 || k_t->ndim != 4) {
        return;
    }

    batch = q_t->shape[0];
    seq = q_t->shape[1];
    heads_q = q_t->shape[2];
    dim_q = q_t->shape[3];
    heads_k = k_t->shape[2];
    dim_k = k_t->shape[3];

    /* cos/sin are [max_pos, head_dim/2]; use the tensor's own row stride. */
    cos_stride = (cos_t->ndim == 2) ? cos_t->shape[1] : (dim_q / 2);
    sin_stride = (sin_t->ndim == 2) ? sin_t->shape[1] : (dim_q / 2);

    for (b = 0; b < batch; ++b) {
        for (s = 0; s < seq; ++s) {
            /* positions[b, s] is an integer row index into cos/sin. */
            const uint64_t p = (uint64_t)pos_data[b * seq + s];
            const float *restrict cos_row = cos_data + p * cos_stride;
            const float *restrict sin_row = sin_data + p * sin_stride;

            for (h = 0; h < heads_q; ++h) {
                const uint64_t off = ((b * seq + s) * heads_q + h) * dim_q;
                norm_and_rope_head(q + off, q_out + off, qw,
                                   cos_row, sin_row, dim_q);
            }

            for (h = 0; h < heads_k; ++h) {
                const uint64_t off = ((b * seq + s) * heads_k + h) * dim_k;
                norm_and_rope_head(k + off, k_out + off, kw,
                                   cos_row, sin_row, dim_k);
            }
        }
    }
}
