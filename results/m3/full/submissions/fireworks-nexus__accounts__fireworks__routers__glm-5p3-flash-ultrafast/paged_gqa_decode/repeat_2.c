#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

/*
 * paged_gqa_decode
 *
 * Single-query grouped-query attention decode over a paged KV cache that is
 * addressed through a per-request block table.
 *
 *   inputs[0] q                f32 [B, Hq, QL, D]     (RoPE preapplied)
 *   inputs[1] k_cache          f32 [NB, Hkv, BS, D]   (RoPE preapplied)
 *   inputs[2] v_cache          f32 [NB, Hkv, BS, D]
 *   inputs[3] block_table      i32 [B, max_blocks]    (-1 = unused entry)
 *   inputs[4] sequence_lengths i32 [B]
 *   outputs[0] out             f32 [B, Hq, QL, D]
 *
 * Semantics (per the task precision lock):
 *   - Logical token j of request b lives at physical block
 *     block_table[b][j / BS], slot j % BS, and is read only when
 *     j < sequence_lengths[b]. Block-table entries beyond the blocks
 *     required by the sequence are -1 padding and are never dereferenced.
 *   - Query head h is served by KV head h * Hkv / Hq (contiguous GQA
 *     groups; identical to h / (Hq / Hkv) when Hq is a multiple of Hkv).
 *   - Attention scores use scale = 1 / sqrt(D) (inverse_sqrt_head_dim).
 *     All attention arithmetic is FP32 with a numerically stable streaming
 *     softmax (running max, running normalizer, running weighted-V
 *     accumulator), so K/V are streamed exactly once per query row and no
 *     temporary score buffer is required.
 *   - Empty or unreadable sequences produce zero outputs.
 */

static void fill_zero_f32(AmebenchTensor *t)
{
    float *p;
    uint64_t i, n;

    if (t == 0 || t->data == 0)
        return;
    p = (float *)t->data;
    n = t->size;
    for (i = 0; i < n; ++i)
        p[i] = 0.0f;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q_t, *kc_t, *vc_t, *bt_t, *sl_t;
    AmebenchTensor *out_t;

    const float *qp, *kp, *vp;
    const int32_t *btp, *slp;
    float *op;

    uint64_t B, Hq, QL, D, NB, Hkv, BS, max_blocks;
    uint64_t k_block_stride, k_head_stride, q_row_stride;
    uint64_t cap, b, h, p, d, j, kvh;
    float scale;

    if (inputs == 0 || outputs == 0)
        return;

    q_t   = &inputs[0];
    kc_t  = &inputs[1];
    vc_t  = &inputs[2];
    bt_t  = &inputs[3];
    sl_t  = &inputs[4];
    out_t = &outputs[0];

    if (q_t == 0 || kc_t == 0 || vc_t == 0 || bt_t == 0 || sl_t == 0 || out_t == 0)
        return;

    /* Rank/dtype sanity: q,out 4-D f32; caches 4-D f32; table 2-D i32;
     * lengths 1-D i32. Anything else: emit zeros rather than guess. */
    if (q_t->ndim != 4 || kc_t->ndim != 4 || vc_t->ndim != 4 ||
        bt_t->ndim != 2 || sl_t->ndim != 1 || out_t->ndim != 4 ||
        q_t->itemsize != 4 || kc_t->itemsize != 4 || vc_t->itemsize != 4 ||
        bt_t->itemsize != 4 || sl_t->itemsize != 4 || out_t->itemsize != 4) {
        fill_zero_f32(out_t);
        return;
    }

    B          = q_t->shape[0];
    Hq         = q_t->shape[1];
    QL         = q_t->shape[2];
    D          = q_t->shape[3];
    NB         = kc_t->shape[0];
    Hkv        = kc_t->shape[1];
    BS         = kc_t->shape[2];
    max_blocks = bt_t->shape[1];

    if (D == 0 || Hq == 0 || Hkv == 0 ||
        kc_t->shape[3] != D || vc_t->shape[3] != D ||
        vc_t->shape[0] != NB || vc_t->shape[1] != Hkv || vc_t->shape[2] != BS ||
        out_t->shape[0] != B || out_t->shape[1] != Hq ||
        out_t->shape[2] != QL || out_t->shape[3] != D) {
        fill_zero_f32(out_t);
        return;
    }

    qp  = (const float *)q_t->data;
    kp  = (const float *)kc_t->data;
    vp  = (const float *)vc_t->data;
    btp = (const int32_t *)bt_t->data;
    slp = (const int32_t *)sl_t->data;
    op  = (float *)out_t->data;

    if (qp == 0 || kp == 0 || vp == 0 || btp == 0 || slp == 0 || op == 0)
        return;

    /* scale = inverse_sqrt_head_dim */
    scale = (float)(1.0 / sqrt((double)D));

    k_block_stride = Hkv * BS * D;   /* floats per physical block   */
    k_head_stride  = BS * D;         /* floats per (block, kv head) */
    q_row_stride   = QL * D;         /* floats per (batch, q head)  */

    /* Tokens beyond what the block table can address are unreachable. */
    cap = (max_blocks == 0 || BS == 0) ? 0 : max_blocks * BS;

    for (b = 0; b < B; ++b) {
        const int32_t *bt_row = btp + b * max_blocks;

        /* Logical sequence length for this request (non-negative, clamped
         * to the number of tokens the table can physically address). */
        uint64_t L = 0;
        int32_t Lraw = slp[b];
        if (Lraw > 0) {
            uint64_t Lu = (uint64_t)Lraw;
            L = (Lu < cap) ? Lu : cap;
        }

        for (h = 0; h < Hq; ++h) {
            const float *khead, *vhead;
            const float *q_head;
            float *o_head;

            kvh = (h * Hkv) / Hq;   /* contiguous GQA grouping */
            khead  = kp + kvh * k_head_stride;
            vhead  = vp + kvh * k_head_stride;
            q_head = qp + (b * Hq + h) * q_row_stride;
            o_head = op + (b * Hq + h) * q_row_stride;

            for (p = 0; p < QL; ++p) {
                const float *qv = q_head + p * D;
                float *ov = o_head + p * D;
                float m = 0.0f;   /* running max score       */
                float l = 0.0f;   /* running sum of exp      */
                int have = 0;     /* seen at least one token */

                /* The output row doubles as the running weighted-V
                 * accumulator; it is zeroed here and normalized at the end. */
                for (d = 0; d < D; ++d)
                    ov[d] = 0.0f;

                for (j = 0; j < L; ++j) {
                    int32_t entry = bt_row[j / BS];
                    const float *kj, *vj;
                    float s, alpha, w;

                    /* -1 padding (and any out-of-range entry) is never
                     * dereferenced; such a token simply does not exist. */
                    if (entry < 0 || (uint64_t)entry >= NB)
                        continue;

                    kj = khead + (uint64_t)entry * k_block_stride + (j % BS) * D;
                    vj = vhead + (uint64_t)entry * k_block_stride + (j % BS) * D;

                    s = 0.0f;
                    for (d = 0; d < D; ++d)
                        s += qv[d] * kj[d];
                    s *= scale;

                    if (!have) {
                        m = s;
                        have = 1;
                    } else if (s > m) {
                        alpha = expf(m - s);
                        l *= alpha;
                        for (d = 0; d < D; ++d)
                            ov[d] *= alpha;
                        m = s;
                    }
                    w = expf(s - m);
                    l += w;
                    for (d = 0; d < D; ++d)
                        ov[d] += w * vj[d];
                }

                if (have && l > 0.0f) {
                    float inv = 1.0f / l;
                    for (d = 0; d < D; ++d)
                        ov[d] *= inv;
                } else {
                    for (d = 0; d < D; ++d)
                        ov[d] = 0.0f;
                }
            }
        }
    }
}
