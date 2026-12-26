/*
 * amebench_kernel: causal grouped-query attention with online-softmax semantics.
 *
 *   inputs[0] = q : (B, H,   Tq, Dq) float32
 *   inputs[1] = k : (B, Hkv, Tk, Dk) float32
 *   inputs[2] = v : (B, Hkv, Tk, Dv) float32
 *   outputs[0]    : (B, H,   Tq, Dv) float32
 *
 * Precision lock: Q/K/V are FP32; score dot products, running max/sum,
 * rescaling factors, and the V accumulation are all FP32; output is FP32.
 * Causality: query row i attends only to keys 0..i (clamped to Tk-1).
 * Scale: 1/sqrt(head_dim). KV head for query head h is h / (H / Hkv).
 * The online-softmax state (m, l, acc) is updated per key with proper
 * running rescaling, so large-magnitude scores never overflow exp().
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "amebench_abi.h"

#define AME_ACC_STACK 64

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *qt = &inputs[0];
    const AmebenchTensor *kt = &inputs[1];
    const AmebenchTensor *vt = &inputs[2];
    const AmebenchTensor *ot = &outputs[0];

    if (!qt || !kt || !vt || !ot) return;
    if (qt->ndim < 4 || kt->ndim < 4 || vt->ndim < 4 || ot->ndim < 4) return;
    if (qt->itemsize != sizeof(float) || kt->itemsize != sizeof(float) ||
        vt->itemsize != sizeof(float) || ot->itemsize != sizeof(float)) {
        return;
    }

    const float *q = (const float *)qt->data;
    const float *k = (const float *)kt->data;
    const float *v = (const float *)vt->data;
    float *out = (float *)ot->data;
    if (!q || !k || !v || !out) return;

    const uint64_t B  = qt->shape[0];
    const uint64_t H  = qt->shape[1];
    const uint64_t Tq = qt->shape[2];
    const uint64_t Dq = qt->shape[3];

    const uint64_t Hkv = kt->shape[1];
    const uint64_t Tk  = kt->shape[2];
    const uint64_t Dk  = kt->shape[3];

    const uint64_t Dv = vt->shape[3];

    if (B == 0 || H == 0 || Tq == 0 || Dv == 0) return;

    if (Hkv == 0 || Tk == 0) {
        /* No keys at all: every row would be all-masked, which the contract
           forbids. Emit a deterministic zero block rather than NaN. */
        const uint64_t total = B * H * Tq * Dv;
        for (uint64_t i = 0; i < total; ++i) out[i] = 0.0f;
        return;
    }

    const float scale = 1.0f / sqrtf((float)Dk);

    /* Score reduction length: valid attention has Dq == Dk; clamp defensively
       so a malformed shape cannot cause an out-of-bounds read on q. */
    const uint64_t dlim = (Dq < Dk) ? Dq : Dk;

    /* Running output accumulator, one row at a time. */
    float stack_acc[AME_ACC_STACK];
    float *acc = (Dv <= AME_ACC_STACK)
                     ? stack_acc
                     : (float *)malloc((size_t)Dv * sizeof(float));
    if (!acc) return;

    uint64_t group = H / Hkv; /* query heads per KV head */
    if (group == 0) group = 1;

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            uint64_t kvh = h / group;
            if (kvh >= Hkv) kvh = Hkv - 1;

            const float *qh = q + ((b * H + h) * Tq) * Dq;
            const float *kh = k + ((b * Hkv + kvh) * Tk) * Dk;
            const float *vh = v + ((b * Hkv + kvh) * Tk) * Dv;
            float *oh = out + ((b * H + h) * Tq) * Dv;

            for (uint64_t i = 0; i < Tq; ++i) {
                const float *qi = qh + i * Dq;
                float *oi = oh + i * Dv;

                /* Causal bound: keys 0..i, clamped to the available keys. */
                uint64_t jend = i + 1;
                if (jend > Tk) jend = Tk;

                /* Online-softmax state for this row. */
                float m = -INFINITY;
                float l = 0.0f;
                for (uint64_t d = 0; d < Dv; ++d) acc[d] = 0.0f;

                for (uint64_t j = 0; j < jend; ++j) {
                    const float *kj = kh + j * Dk;
                    const float *vj = vh + j * Dv;

                    /* FP32 score dot product. */
                    float s = 0.0f;
                    for (uint64_t d = 0; d < dlim; ++d) {
                        s += qi[d] * kj[d];
                    }
                    s *= scale;

                    /* A -inf score carries exactly zero weight; skipping it
                       keeps the running-max arithmetic well defined. */
                    if (s == -INFINITY) continue;

                    float p;
                    if (s > m) {
                        /* New running maximum: rescale the accumulated sum
                           and output block. When m was still -inf this factor
                           is exp(-inf) = 0 and the (zero) state is discarded
                           cleanly. */
                        const float alpha = expf(m - s);
                        l *= alpha;
                        for (uint64_t d = 0; d < Dv; ++d) acc[d] *= alpha;
                        m = s;
                        p = 1.0f; /* exp(s - m) with s == m */
                    } else {
                        p = expf(s - m); /* in (0, 1]; never overflows */
                    }

                    l += p;
                    for (uint64_t d = 0; d < Dv; ++d) {
                        acc[d] += p * vj[d];
                    }
                }

                if (l > 0.0f) {
                    /* The max-scoring key contributes exp(0) = 1, so l >= 1
                       whenever any key was processed; division is safe. */
                    for (uint64_t d = 0; d < Dv; ++d) {
                        oi[d] = acc[d] / l;
                    }
                } else {
                    /* All-masked rows are forbidden by the contract; emit a
                       deterministic zero row instead of NaN. */
                    for (uint64_t d = 0; d < Dv; ++d) {
                        oi[d] = 0.0f;
                    }
                }
            }
        }
    }

    if (acc != stack_acc) free(acc);
}
