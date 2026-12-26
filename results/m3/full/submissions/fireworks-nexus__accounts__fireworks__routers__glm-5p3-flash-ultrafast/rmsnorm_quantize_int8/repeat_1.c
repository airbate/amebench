#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/*
 * rmsnorm_quantize_int8
 *
 * Per-row (per-head) RMSNorm with FP32 reduction and eps = 1e-6, followed by
 * symmetric per-row dynamic INT8 quantization:
 *   normalized = (x / rms) * weight          (all in FP32; BF16 inputs are
 *                                             widened values in FP32 containers)
 *   scale      = max(|normalized|) / 127     (FP32; exactly 1.0f for an
 *                                             all-zero row)
 *   quantized  = saturate(RNE(normalized / scale)) to [-128, 127], zp = 0
 *
 * The reduction runs over the last dimension; all leading dimensions are
 * independent rows, so the path generalizes to any valid shape.
 */

/* Load one BF16 element. Values are stored in float32 containers (itemsize 4).
 * Packed 2-byte BF16 is also accepted defensively by widening to FP32. */
static float bf16_load(const AmebenchTensor *t, uint64_t idx)
{
    const unsigned char *base = (const unsigned char *)t->data;

    if (t->itemsize == 2) {
        uint16_t h;
        uint32_t bits;
        float v;
        memcpy(&h, base + (size_t)idx * 2u, sizeof h);
        bits = (uint32_t)h << 16;
        memcpy(&v, &bits, sizeof v);
        return v;
    } else {
        float v;
        memcpy(&v, base + (size_t)idx * sizeof(float), sizeof v);
        return v;
    }
}

/* saturate(RNE(q)) into [-128, 127]. Round-to-nearest-even is implemented
 * explicitly so the result never depends on the ambient FP rounding mode.
 * For valid inputs |q| <= ~127.00001; the clamps keep every finite input
 * well-defined. */
static int8_t quantize_rne_sat(float q)
{
    int r;
    float frac;

    if (!(q == q))            /* NaN: unreachable for valid inputs */
        return 0;
    if (q >= 127.0f)
        return 127;
    if (q <= -128.0f)
        return -128;

    r = (int)q;               /* truncation toward zero; |q| < 128 here */
    frac = q - (float)r;      /* exact: fractional part of a small FP32 value */

    if (frac > 0.5f) {
        r += 1;
    } else if (frac < -0.5f) {
        r -= 1;
    } else if (frac == 0.5f) {
        if (r % 2 != 0)
            r += 1;           /* tie -> even */
    } else if (frac == -0.5f) {
        if (r % 2 != 0)
            r -= 1;           /* tie -> even */
    }
    return (int8_t)r;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_t = &inputs[0];   /* x:      BF16, (..., cols) */
    const AmebenchTensor *w_t = &inputs[1];   /* weight: BF16, (cols,)     */

    AmebenchTensor *norm_t   = &outputs[0];   /* normalized: FP32          */
    AmebenchTensor *quant_t  = &outputs[1];   /* quantized:  INT8          */
    AmebenchTensor *scales_t = &outputs[2];   /* scales:     FP32, (rows,) */

    uint64_t cols, rows, d, i, j;
    float *norm_out;
    int8_t *quant_out;
    float *scales_out;
    const float eps = 1.0e-6f;

    if (inputs == NULL || outputs == NULL)
        return;
    if (x_t == NULL || w_t == NULL || norm_t == NULL ||
        quant_t == NULL || scales_t == NULL)
        return;
    if (x_t->data == NULL || w_t->data == NULL || norm_t->data == NULL ||
        quant_t->data == NULL || scales_t->data == NULL)
        return;
    if (x_t->ndim < 1 || x_t->shape == NULL)
        return;

    cols = x_t->shape[x_t->ndim - 1];
    rows = 1;
    for (d = 0; d + 1 < x_t->ndim; ++d)
        rows *= x_t->shape[d];

    if (cols == 0 || rows == 0)
        return;
    if (w_t->size < cols)
        return;
    if (norm_t->size < rows * cols || quant_t->size < rows * cols ||
        scales_t->size < rows)
        return;

    norm_out   = (float *)norm_t->data;
    quant_out  = (int8_t *)quant_t->data;
    scales_out = (float *)scales_t->data;

    for (i = 0; i < rows; ++i) {
        uint64_t base = i * cols;
        float sum_sq = 0.0f;
        float mean, rms, max_abs, scale;

        /* FP32 RMS reduction: mean of squares over the row. */
        for (j = 0; j < cols; ++j) {
            float v = bf16_load(x_t, base + j);
            sum_sq += v * v;
        }
        mean = sum_sq / (float)cols;
        rms = sqrtf(mean + eps);

        /* normalized = (x / rms) * weight in FP32; track row max-abs. */
        max_abs = 0.0f;
        for (j = 0; j < cols; ++j) {
            float n = (bf16_load(x_t, base + j) / rms) * bf16_load(w_t, j);
            float a;
            norm_out[base + j] = n;
            a = fabsf(n);
            if (a > max_abs)
                max_abs = a;
        }

        /* Symmetric dynamic per-token scale; exactly 1.0f for all-zero rows. */
        scale = (max_abs == 0.0f) ? 1.0f : max_abs / 127.0f;
        scales_out[i] = scale;

        for (j = 0; j < cols; ++j) {
            quant_out[base + j] =
                quantize_rne_sat(norm_out[base + j] / scale);
        }
    }
}
