#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/*
 * qk_rmsnorm_rope
 *
 * For every (batch b, sequence s, head h):
 *   1. RMSNorm over exactly head_dim elements, accumulated in FP32:
 *          y = x * (1 / sqrt(mean(x^2) + eps)) * w
 *      with eps = 1e-6 and a separate BF16 weight for Q and for K.
 *   2. Rotate-half RoPE indexed by positions[b, s] using the FP32 cos/sin
 *      rows, pairing (i, i + D/2):
 *          out[i]       = y[i]       * c - y[i + D/2] * s
 *          out[i + D/2] = y[i + D/2] * c + y[i]       * s
 *   3. Emit FP32.
 *
 * BF16 tensors arrive as RNE-quantized values in float32 containers, so
 * elements are read as floats; all arithmetic between the read and the FP32
 * store is done in FP32. All extents come from the runtime descriptors
 * (activations [B, S, H, D], weights [D], cos/sin [P, D/2], positions [B, S]);
 * no public shape is hard-coded.
 */

static inline float load_f32(const void *base, uint64_t idx) {
    float v;
    memcpy(&v, (const char *)base + (size_t)idx * sizeof(float), sizeof v);
    return v;
}

static inline int32_t load_i32(const void *base, uint64_t idx) {
    int32_t v;
    memcpy(&v, (const char *)base + (size_t)idx * sizeof(int32_t), sizeof v);
    return v;
}

/* positions is declared int32; accept int64 containers too, defensively. */
static inline int64_t load_pos_index(const void *base, uint64_t itemsize, uint64_t idx) {
    if (itemsize == 8) {
        int64_t v;
        memcpy(&v, (const char *)base + (size_t)idx * sizeof(int64_t), sizeof v);
        return v;
    }
    return (int64_t)load_i32(base, idx);
}

/* bfloat16 payload: itemsize 4 means a quantized value already stored in a
 * float32 container; itemsize 2 means native bfloat16 bits, which widen to
 * float32 by zero-extending into the low half. */
static inline float load_bf16(const void *base, uint64_t itemsize, uint64_t idx) {
    if (itemsize == 2) {
        uint16_t bits;
        memcpy(&bits, (const char *)base + (size_t)idx * sizeof(uint16_t), sizeof bits);
        uint32_t wide = (uint32_t)bits << 16;
        float v;
        memcpy(&v, &wide, sizeof v);
        return v;
    }
    return load_f32(base, idx);
}

/* RMSNorm + rotate-half RoPE for one head of D elements. The head is staged
 * in out (FP32) before the in-place rotation; both elements of a rotation
 * pair are read before either is written, so the in-place update is safe. */
static void rmsnorm_rope_head(const void *x_base, uint64_t x_itemsize, uint64_t x_off,
                              const void *w_base, uint64_t w_itemsize,
                              float *out, uint64_t D, float eps,
                              const float *cos_row, const float *sin_row) {
    const uint64_t half = D / 2;
    uint64_t i;

    /* FP32 reduction of sum of squares over exactly head_dim elements. */
    float sumsq = 0.0f;
    for (i = 0; i < D; ++i) {
        const float v = load_bf16(x_base, x_itemsize, x_off + i);
        out[i] = v;
        sumsq += v * v;
    }

    const float inv_rms = 1.0f / sqrtf(sumsq / (float)D + eps);

    /* Normalized value scaled by the per-channel BF16 weight, kept in FP32. */
    for (i = 0; i < D; ++i) {
        const float w = load_bf16(w_base, w_itemsize, i);
        out[i] = out[i] * inv_rms * w;
    }

    /* Rotate-half RoPE with this position's FP32 cos/sin row. */
    for (i = 0; i < half; ++i) {
        const float c = cos_row[i];
        const float s = sin_row[i];
        const float a = out[i];
        const float b = out[i + half];
        out[i] = a * c - b * s;
        out[i + half] = b * c + a * s;
    }
}

/* Head count for an activation tensor holding B*S tokens with head_dim D. */
static uint64_t derive_heads(const AmebenchTensor *t, uint64_t bs, uint64_t D) {
    if (D == 0) return 0;
    if (t->ndim >= 4) return t->shape[2];            /* [B, S, H, D]       */
    if (t->ndim == 3) {                              /* [B, S, H*D]        */
        const uint64_t lead = t->shape[0] * t->shape[1];
        return lead ? t->size / (lead * D) : 0;
    }
    if (t->ndim == 2) {                              /* [B*S, H*D]         */
        return t->shape[0] ? t->size / (t->shape[0] * D) : 0;
    }
    return bs ? t->size / (bs * D) : 0;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float eps = 1.0e-06f;

    const AmebenchTensor *q_t   = &inputs[0];
    const AmebenchTensor *k_t   = &inputs[1];
    const AmebenchTensor *qw_t  = &inputs[2];
    const AmebenchTensor *kw_t  = &inputs[3];
    const AmebenchTensor *cos_t = &inputs[4];
    const AmebenchTensor *sin_t = &inputs[5];
    const AmebenchTensor *pos_t = &inputs[6];

    AmebenchTensor *qo_t = &outputs[0];
    AmebenchTensor *ko_t = &outputs[1];

    if (!q_t || !k_t || !qw_t || !kw_t || !cos_t || !sin_t || !pos_t ||
        !qo_t || !ko_t)
        return;
    if (!q_t->data || !k_t->data || !qw_t->data || !kw_t->data ||
        !cos_t->data || !sin_t->data || !pos_t->data ||
        !qo_t->data || !ko_t->data)
        return;

    /* head_dim: last activation extent when declared, else the weight length. */
    uint64_t Dq = (q_t->ndim >= 4) ? q_t->shape[3] : qw_t->size;
    uint64_t Dk = (k_t->ndim >= 4) ? k_t->shape[3] : kw_t->size;
    if (Dq == 0 || Dk == 0) return;

    /* Batch and sequence extents: positions is [B, S]. */
    uint64_t B = 1, S = 1;
    if (pos_t->ndim >= 2) {
        B = pos_t->shape[0];
        S = pos_t->shape[1];
    } else if (q_t->ndim >= 2) {
        B = q_t->shape[0];
        S = q_t->shape[1];
    } else {
        S = pos_t->size;
    }
    if (B == 0 || S == 0) return;
    const uint64_t BS = B * S;

    const uint64_t Hq = derive_heads(q_t, BS, Dq);
    const uint64_t Hk = derive_heads(k_t, BS, Dk);

    /* cos/sin rows are indexed directly by position; the row length comes
     * from the tensor itself (head_dim/2 for the declared layout). */
    const uint64_t half_ref = (Dq / 2 > Dk / 2) ? (Dq / 2) : (Dk / 2);
    const uint64_t cos_stride = (cos_t->ndim >= 2) ? cos_t->shape[1] : half_ref;
    const uint64_t sin_stride = (sin_t->ndim >= 2) ? sin_t->shape[1] : half_ref;

    float *const q_out = (float *)qo_t->data;
    float *const k_out = (float *)ko_t->data;

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t s = 0; s < S; ++s) {
            const uint64_t token = b * S + s;
            const int64_t p = load_pos_index(pos_t->data, pos_t->itemsize, token);
            const float *cos_row = (const float *)cos_t->data + (uint64_t)p * cos_stride;
            const float *sin_row = (const float *)sin_t->data + (uint64_t)p * sin_stride;

            for (uint64_t h = 0; h < Hq; ++h) {
                const uint64_t off = (token * Hq + h) * Dq;
                rmsnorm_rope_head(q_t->data, q_t->itemsize, off,
                                  qw_t->data, qw_t->itemsize,
                                  q_out + off, Dq, eps, cos_row, sin_row);
            }
            for (uint64_t h = 0; h < Hk; ++h) {
                const uint64_t off = (token * Hk + h) * Dk;
                rmsnorm_rope_head(k_t->data, k_t->itemsize, off,
                                  kw_t->data, kw_t->itemsize,
                                  k_out + off, Dk, eps, cos_row, sin_row);
            }
        }
    }
}
