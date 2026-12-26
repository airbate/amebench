#include <math.h>
#include "amebench_abi.h"

/*
 * amebench kernel: flash_attention_causal_gqa_online
 *
 * Causal grouped-query attention with stable online-softmax semantics
 * and FP32 accumulation.
 *
 *   q   : [B, H,   Sq, Dq]  float32
 *   k   : [B, Hkv, Sk, Dk]  float32
 *   v   : [B, Hkv, Sk, Dv]  float32
 *   out : [B, H,   Sq, Dv]  float32
 *
 *   - scale = 1 / sqrt(head_dim)
 *   - query row i attends only to keys 0..i (causal)
 *   - kv head for query head h is h / (H / Hkv)
 *   - dot products, running max/sum, rescaling, and V accumulation
 *     are all performed in FP32; output is FP32
 *   - every row has at least its diagonal key, so the normalizer is >= 1
 *
 * The online-softmax state (running max m, running sum l, rescaled
 * accumulator) is maintained per output row; the accumulator lives
 * directly in the output buffer, which never aliases the inputs.
 */

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *qt = &inputs[0];
    const AmebenchTensor *kt = &inputs[1];
    const AmebenchTensor *vt = &inputs[2];
    AmebenchTensor *ot = &outputs[0];

    if (!qt || !kt || !vt || !ot) return;
    if (!qt->data || !kt->data || !vt->data || !ot->data) return;
    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 || ot->ndim != 4) return;

    const float *q = (const float *)qt->data;
    const float *k = (const float *)kt->data;
    const float *v = (const float *)vt->data;
    float *o = (float *)ot->data;

    const uint64_t B   = qt->shape[0];
    const uint64_t H   = qt->shape[1];
    const uint64_t Sq  = qt->shape[2];
    const uint64_t Dq  = qt->shape[3];
    const uint64_t Hkv = kt->shape[1];
    const uint64_t Sk  = kt->shape[2];
    const uint64_t Dk  = kt->shape[3];
    const uint64_t Dv  = vt->shape[3];

    if (B == 0 || H == 0 || Sq == 0 || Hkv == 0 || Dq == 0) return;

    if (Sk == 0) {
        /* No keys at all: every row would be fully masked, which is
         * forbidden for this op; emit zeros rather than NaNs. */
        const uint64_t n = qt->size;
        for (uint64_t x = 0; x < n; ++x) o[x] = 0.0f;
        return;
    }

    /* Queries per KV head (grouped-query attention). */
    uint64_t group = 1;
    if (H >= Hkv && (H % Hkv) == 0) {
        group = H / Hkv;
    } else {
        group = (H + Hkv - 1) / Hkv; /* defensive: uneven grouping */
    }

    const float scale = 1.0f / sqrtf((float)Dq);

    /* Contraction widths (equal for valid shapes; min() is defensive). */
    const uint64_t Ddot = (Dq < Dk) ? Dq : Dk;
    const uint64_t Dacc = (Dq < Dv) ? Dq : Dv;

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            uint64_t kvh = h / group;
            if (kvh >= Hkv) kvh = Hkv - 1;

            const float *khead = k + (b * Hkv + kvh) * Sk * Dk;
            const float *vhead = v + (b * Hkv + kvh) * Sk * Dv;

            for (uint64_t i = 0; i < Sq; ++i) {
                const float *qrow = q + ((b * H + h) * Sq + i) * Dq;
                float *orow = o + ((b * H + h) * Sq + i) * Dq;

                /* Online softmax state for this row. */
                float m = 0.0f; /* running max of scaled scores   */
                float l = 0.0f; /* running sum of exponentials    */
                for (uint64_t d = 0; d < Dq; ++d) orow[d] = 0.0f;

                uint64_t jmax = i; /* causal: row i sees keys 0..i */
                if (jmax > Sk - 1) jmax = Sk - 1;

                for (uint64_t j = 0; j <= jmax; ++j) {
                    const float *krow = khead + j * Dk;
                    const float *vrow = vhead + j * Dv;

                    float s = 0.0f;
                    for (uint64_t d = 0; d < Ddot; ++d) {
                        s += qrow[d] * krow[d];
                    }
                    s *= scale;

                    if (j == 0) {
                        /* First (diagonal) key seeds the state; this
                         * also avoids inf - inf when m is -inf. */
                        m = s;
                        l = 1.0f;
                        for (uint64_t d = 0; d < Dacc; ++d) orow[d] = vrow[d];
                    } else if (s > m) {
                        /* New running max: rescale accumulator and sum
                         * so intermediate values cannot overflow. */
                        const float alpha = expf(m - s); /* in (0, 1] */
                        l = l * alpha + 1.0f;
                        for (uint64_t d = 0; d < Dacc; ++d) {
                            orow[d] = orow[d] * alpha + vrow[d];
                        }
                        m = s;
                    } else {
                        const float w = expf(s - m); /* in (0, 1] */
                        l += w;
                        for (uint64_t d = 0; d < Dacc; ++d) {
                            orow[d] += w * vrow[d];
                        }
                    }
                }

                if (l > 0.0f) {
                    const float inv_l = 1.0f / l;
                    for (uint64_t d = 0; d < Dq; ++d) orow[d] *= inv_l;
                } else {
                    for (uint64_t d = 0; d < Dq; ++d) orow[d] = 0.0f;
                }
            }
        }
    }
}
