#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

/*
 * rmsnorm_quantize_int8
 *
 * For every row (last tensor dimension) of x, independently:
 *
 *   1. FP32 RMS reduction over the bf16-container values:
 *          rms = sqrt( sum_j x_j^2 / H + eps ),  eps = 1e-6.
 *      The bf16 inputs are RNE-quantized values stored in float32
 *      containers, so reading them as float is exact.
 *   2. normalized_j = (x_j / rms) * weight_j, every op rounded to FP32.
 *      normalized is FP32 before max-abs is taken.
 *   3. scale = max_j |normalized_j| / 127 in FP32, or exactly 1.0f for
 *      an all-zero row.
 *   4. quantized_j = saturate[-128, 127]( RNE(normalized_j / scale) )
 *      with zero_point = 0 (symmetric).
 *
 * All arithmetic is IEEE-754 FP32 in the default round-to-nearest-even
 * mode; rintf() performs the RNE integer rounding. Inputs are never
 * mutated and outputs never alias inputs.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_t = &inputs[0];  /* bf16 containers, [..., H] */
    const AmebenchTensor *w_t = &inputs[1];  /* bf16 containers, [H]      */

    AmebenchTensor *norm_t   = &outputs[0];  /* float32, [rows, H]        */
    AmebenchTensor *quant_t  = &outputs[1];  /* int8,    [rows, H]        */
    AmebenchTensor *scales_t = &outputs[2];  /* float32, [rows]           */

    if (x_t == 0 || w_t == 0 || norm_t == 0 || quant_t == 0 || scales_t == 0) {
        return;
    }

    const float *x     = (const float *)x_t->data;
    const float *w     = (const float *)w_t->data;
    float       *norm  = (float *)norm_t->data;
    int8_t      *quant = (int8_t *)quant_t->data;
    float       *scales = (float *)scales_t->data;

    if (x == 0 || w == 0 || norm == 0 || quant == 0 || scales == 0) {
        return;
    }

    if (x_t->ndim == 0 || x_t->size == 0) {
        return;
    }

    /* Normalization axis is the last dimension; all leading dimensions
     * are flattened into independent rows (per-head independence). */
    const uint64_t H = x_t->shape[x_t->ndim - 1];
    if (H == 0) {
        return;
    }

    const uint64_t rows = x_t->size / H;

    const float eps = 1.0e-6f;

    for (uint64_t r = 0; r < rows; ++r) {
        const float *xrow = x + r * H;
        float *nrow = norm + r * H;
        int8_t *qrow = quant + r * H;

        /* 1. FP32 sum of squares over the row. */
        float sum_sq = 0.0f;
        for (uint64_t j = 0; j < H; ++j) {
            const float v = xrow[j];
            sum_sq += v * v;
        }

        const float mean_sq = sum_sq / (float)H;
        const float rms = sqrtf(mean_sq + eps);

        /* 2. Elementwise normalize and apply weight, rounded to FP32. */
        for (uint64_t j = 0; j < H; ++j) {
            nrow[j] = (xrow[j] / rms) * w[j];
        }

        /* 3. Max-abs of the FP32 normalized row. */
        float maxabs = 0.0f;
        for (uint64_t j = 0; j < H; ++j) {
            const float a = fabsf(nrow[j]);
            if (a > maxabs) {
                maxabs = a;
            }
        }

        /* Symmetric per-token scale; exactly 1.0f for an all-zero row. */
        const float scale = (maxabs == 0.0f) ? 1.0f : maxabs / 127.0f;
        scales[r] = scale;

        /* 4. RNE to integer, then saturate to INT8 (zero_point = 0). */
        for (uint64_t j = 0; j < H; ++j) {
            const float q = nrow[j] / scale;
            const float rq = rintf(q); /* round-to-nearest-even */
            int32_t iv;

            if (rq >= 127.0f) {
                iv = 127;
            } else if (rq <= -128.0f) {
                iv = -128;
            } else {
                iv = (int32_t)rq;
            }

            qrow[j] = (int8_t)iv;
        }
    }
}
