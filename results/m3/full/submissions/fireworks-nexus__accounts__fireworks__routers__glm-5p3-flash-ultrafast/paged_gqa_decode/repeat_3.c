/*
 * amebench: paged_gqa_decode
 *
 * Single-query grouped-query attention decode over a paged KV cache.
 *
 *   out[b,h,p,:] = softmax_j( (q[b,h,p,:] . K[b,j,:]) * scale ) . V[b,j,:]
 *
 * scale = 1/sqrt(head_dim). Logical token j of request b lives at physical
 * block block_table[b, j/BS], slot j % BS, where BS is the runtime cache
 * block size. Only tokens with j < sequence_lengths[b] are read; negative
 * table entries (-1 padding) are never dereferenced. Query head h reads
 * KV head (h*Hkv)/Hq. Q, K, V and all attention arithmetic are FP32; the
 * softmax is max-subtracted for numerical stability.
 */
#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    if (!inputs || !outputs || !outputs[0].data) return;

    const AmebenchTensor *qt = &inputs[0]; /* q:              [B, Hq, QL, D]    f32 */
    const AmebenchTensor *kt = &inputs[1]; /* k_cache:   [NB, Hkv, BS, D]       f32 */
    const AmebenchTensor *vt = &inputs[2]; /* v_cache:   [NB, Hkv, BS, D]       f32 */
    const AmebenchTensor *bt = &inputs[3]; /* block_table:      [B, max_blocks] i32 */
    const AmebenchTensor *st = &inputs[4]; /* sequence_lengths: [B]             i32 */
    AmebenchTensor *ot = &outputs[0];      /* out:              [B, Hq, QL, D]  f32 */

    float *restrict out = (float *)ot->data;

    /* Zero-fill first: also the correct result for empty sequences. */
    for (uint64_t i = 0; i < ot->size; ++i) out[i] = 0.0f;

    if (!qt->data || !kt->data || !vt->data || !bt->data || !st->data) return;
    if (qt->ndim < 4 || kt->ndim < 4 || vt->ndim < 4 || bt->ndim < 2 ||
        st->ndim < 1 || ot->ndim < 4) return;
    if (qt->itemsize != 4 || kt->itemsize != 4 || vt->itemsize != 4 ||
        bt->itemsize != 4 || st->itemsize != 4 || ot->itemsize != 4) return;

    const uint64_t B  = qt->shape[0];
    const uint64_t Hq = qt->shape[1];
    const uint64_t QL = qt->shape[2];
    const uint64_t D  = qt->shape[3];

    const uint64_t NB  = kt->shape[0];
    const uint64_t Hkv = kt->shape[1];
    const uint64_t BS  = kt->shape[2];

    const uint64_t max_blocks = bt->shape[1];

    if (D == 0 || Hq == 0 || BS == 0 || max_blocks == 0) return;
    if (kt->shape[3] != D) return;
    if (vt->shape[0] != NB || vt->shape[1] != Hkv || vt->shape[2] != BS ||
        vt->shape[3] != D) return;
    if (ot->shape[0] != B || ot->shape[1] != Hq || ot->shape[2] != QL ||
        ot->shape[3] != D) return;

    const uint64_t q_elems  = B * Hq * QL * D;
    const uint64_t kv_elems = NB * Hkv * BS * D;
    if (qt->size < q_elems || kt->size < kv_elems || vt->size < kv_elems ||
        ot->size < q_elems || bt->size < B * max_blocks || st->size < B) return;

    const float *restrict q  = (const float *)qt->data;
    const float *restrict kc = (const float *)kt->data;
    const float *restrict vc = (const float *)vt->data;
    const int32_t *restrict block_table = (const int32_t *)bt->data;
    const int32_t *restrict seq_lens    = (const int32_t *)st->data;

    /* scale = inverse_sqrt_head_dim, rounded to FP32 once. */
    const float scale = (float)(1.0 / sqrt((double)D));

    /* A block table row can address at most max_blocks * BS logical tokens. */
    const uint64_t cap = max_blocks * BS;

    uint64_t max_len = 0;
    for (uint64_t b = 0; b < B; ++b) {
        const int32_t L = seq_lens[b];
        if (L <= 0) continue;
        uint64_t len = (uint64_t)L;
        if (len > cap) len = cap;
        if (len > max_len) max_len = len;
    }

    float *scores = (float *)malloc((size_t)max_len * sizeof(float));
    float *accv   = (float *)malloc((size_t)D * sizeof(float));
    if (!accv || (max_len > 0 && !scores)) {
        free(scores);
        free(accv);
        return;
    }

    for (uint64_t b = 0; b < B; ++b) {
        const int32_t L = seq_lens[b];
        uint64_t seq = 0;
        if (L > 0) {
            seq = (uint64_t)L;
            if (seq > cap) seq = cap;
        }
        if (seq == 0) continue; /* nothing to attend to: output stays zero */

        const int32_t *restrict bt_row =
            block_table + (size_t)b * (size_t)max_blocks;

        for (uint64_t h = 0; h < Hq; ++h) {
            const uint64_t kvh = (h * Hkv) / Hq; /* GQA: query head -> KV head */

            for (uint64_t p = 0; p < QL; ++p) {
                const float *restrict qp = q + ((b * Hq + h) * QL + p) * D;

                /* Pass 1: scaled QK^T for every readable token, track max. */
                float m = -INFINITY;
                for (uint64_t j = 0; j < seq; ++j) {
                    float s = -INFINITY;
                    const int32_t blk = bt_row[j / BS];
                    if (blk >= 0 && (uint64_t)blk < NB) {
                        const float *restrict kp = kc +
                            (((uint64_t)blk * Hkv + kvh) * BS + (j % BS)) * D;
                        float dot = 0.0f;
                        for (uint64_t d = 0; d < D; ++d) dot += qp[d] * kp[d];
                        s = dot * scale;
                    }
                    scores[j] = s;
                    if (s > m) m = s;
                }

                float *restrict op = out + ((b * Hq + h) * QL + p) * D;
                if (m == -INFINITY) continue; /* no readable token: zeros */

                /* Pass 2: stable softmax weights, unnormalized V accumulation. */
                for (uint64_t d = 0; d < D; ++d) accv[d] = 0.0f;
                float l = 0.0f;
                for (uint64_t j = 0; j < seq; ++j) {
                    const float e = expf(scores[j] - m); /* expf(-inf) == 0 */
                    if (e == 0.0f) continue;
                    l += e;
                    const int32_t blk = bt_row[j / BS];
                    if (blk >= 0 && (uint64_t)blk < NB) {
                        const float *restrict vp = vc +
                            (((uint64_t)blk * Hkv + kvh) * BS + (j % BS)) * D;
                        for (uint64_t d = 0; d < D; ++d) accv[d] += e * vp[d];
                    }
                }

                if (l > 0.0f) {
                    const float inv_l = 1.0f / l;
                    for (uint64_t d = 0; d < D; ++d) op[d] = accv[d] * inv_l;
                }
            }
        }
    }

    free(scores);
    free(accv);
}
