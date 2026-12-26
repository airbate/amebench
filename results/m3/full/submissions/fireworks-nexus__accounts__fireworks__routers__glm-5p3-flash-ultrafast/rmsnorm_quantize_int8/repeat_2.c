#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

/*
 * rmsnorm_quantize_int8
 *
 * Per-row (per-head-independent) RMSNorm followed by symmetric per-token
 * dynamic INT8 quantization, honoring the task's precision lock:
 *
 *   - x and weight are BF16 values shipped in float32 containers and are
 *     read directly as floats (each payload is the exact BF16 value).
 *   - The RMS reduction is done in FP32:
 *         rms = sqrtf(sum_j x_j^2 / N + 1e-6f)
 *   - normalized_j = (x_j * weight_j) / rms in FP32.  The product of two
 *     BF16 significands (8 x 8 bits) is exact in FP32, so each normalized
 *     element incurs a single FP32 rounding; those FP32-rounded values are
 *     stored and are what max-abs and the quantizer consume.
 *   - scale = max(abs(normalized)) / 127 in FP32, or exactly 1.0f for an
 *     all-zero row (zero_scale).
 *   - quantized_j = saturate[-128, 127](RNE(normalized_j / scale)) with
 *     zero_point = 0, stored as int8.  rintf() under the default
 *     round-to-nearest-even FP mode implements the RNE tie rule.
 *
 * The kernel is shape-general: rows come from the runtime shape of x
 * (leading dimensions are batch/head, the last dimension is reduced and
 * matches the weight), and scales has one entry per row.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_t = &inputs[0];          /* [R..., C] bf16-as-f32 */
    const AmebenchTensor *w_t = &inputs[1];          /* [C]      bf16-as-f32 */

    AmebenchTensor *norm_t   = &outputs[0];          /* [R..., C] f32 */
    AmebenchTensor *quant_t  = &outputs[1];          /* [R..., C] i8  */
    AmebenchTensor *scales_t = &outputs[2];          /* [R...]   f32  */

    const float *x = (const float *)x_t->data;
    const float *w = (const float *)w_t->data;
    float *normalized = (float *)norm_t->data;
    int8_t *quantized = (int8_t *)quant_t->data;
    float *scales = (float *)scales_t->data;

    const uint64_t ndim = x_t->ndim;
    const uint64_t cols = (ndim > 0) ? x_t->shape[ndim - 1] : 0;
    const uint64_t rows = (cols > 0) ? x_t->size / cols : 0;

    const float eps = 1.0e-6f;

    for (uint64_t r = 0; r < rows; ++r) {
        const float *xrow = x + r * cols;
        float *nrow = normalized + r * cols;
        int8_t *qrow = quantized + r * cols;

        /* FP32 mean-of-squares reduction over the row. */
        float sumsq = 0.0f;
        for (uint64_t j = 0; j < cols; ++j) {
            const float v = xrow[j];
            sumsq += v * v;
        }
        const float mean = sumsq / (float)cols;
        const float rms = sqrtf(mean + eps);

        /* Apply weight and normalize; one FP32 rounding per element. */
        for (uint64_t j = 0; j < cols; ++j) {
            nrow[j] = (xrow[j] * w[j]) / rms;
        }

        /* Max-abs over the FP32-rounded normalized row. */
        float max_abs = 0.0f;
        for (uint64_t j = 0; j < cols; ++j) {
            const float a = fabsf(nrow[j]);
            if (a > max_abs) {
                max_abs = a;
            }
        }

        /* Symmetric per-token scale; all-zero rows use exactly 1.0f. */
        const float scale = (max_abs == 0.0f) ? 1.0f : max_abs / 127.0f;
        scales[r] = scale;

        /* RNE to integer (default FP rounding mode) with int8 saturation. */
        for (uint64_t j = 0; j < cols; ++j) {
            const float q = nrow[j] / scale;
            const float rq = rintf(q);
            int32_t iq = (int32_t)rq;
            if (iq < -128) {
                iq = -128;
            } else if (iq > 127) {
                iq = 127;
            }
            qrow[j] = (int8_t)iq;
        }
    }
}
