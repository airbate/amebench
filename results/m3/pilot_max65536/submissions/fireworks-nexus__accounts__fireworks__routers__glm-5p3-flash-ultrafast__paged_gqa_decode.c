#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>

/*
 * paged_gqa_decode
 *
 * Grouped-query attention decode against a paged KV cache.
 *
 *   q              [batch, q_heads, q_len, head_dim]          float32
 *   k_cache        [nblocks, kv_heads, block_size, head_dim]  float32
 *   v_cache        [nblocks, kv_heads, block_size, head_dim]  float32
 *   block_table    [batch, max_blocks]                        int32
 *   seq_lengths    [batch]                                    int32
 *   out            [batch, q_heads, q_len, head_dim]          float32
 *
 * Logical token j of request b maps to physical block
 * block_table[b][j / block_size], slot j % block_size, and is read only
 * when j < seq_lengths[b]. Block-table entries of -1 are unused padding.
 * Q and K are already RoPE-applied; positions never index physical memory.
 * Scores are dot(q, k) * (1 / sqrt(head_dim)); softmax is max-subtracted
 * and all attention arithmetic is float32. Empty sequences yield zeros.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *kcache = (const float *)inputs[1].data;
    const float *vcache = (const float *)inputs[2].data;
    const int32_t *block_table = (const int32_t *)inputs[3].data;
    const int32_t *seqlen = (const int32_t *)inputs[4].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];   /* batch */
    const uint64_t Hq = inputs[0].shape[1];  /* query heads */
    const uint64_t QL = inputs[0].shape[2];  /* query tokens (1 for decode) */
    const uint64_t D = inputs[0].shape[3];   /* head dimension */

    const uint64_t NBLK = inputs[1].shape[0]; /* physical KV blocks */
    const uint64_t Hkv = inputs[1].shape[1];  /* KV heads */
    const uint64_t BSZ = inputs[1].shape[2];  /* tokens per block */
    const uint64_t DKk = inputs[1].shape[3];
    const uint64_t DKv = inputs[2].shape[3];

    const uint64_t MB = (inputs[3].ndim > 1) ? inputs[3].shape[1] : 0;

    uint64_t hd = D; /* head dimension actually used for QK/V products */
    if (DKk < hd)
        hd = DKk;
    if (DKv < hd)
        hd = DKv;

    const float scale = (float)(1.0 / sqrt((double)D));

    for (uint64_t b = 0; b < B; ++b) {
        int64_t L = (int64_t)seqlen[b];
        if (L < 0 || BSZ == 0)
            L = 0;

        for (uint64_t h = 0; h < Hq; ++h) {
            /* GQA mapping: contiguous groups of query heads share a KV head. */
            const uint64_t kvh = (h * Hkv) / Hq;

            for (uint64_t p = 0; p < QL; ++p) {
                const float *qp = q + ((b * Hq + h) * QL + p) * D;
                float *op = out + ((b * Hq + h) * QL + p) * D;

                for (uint64_t d = 0; d < D; ++d)
                    op[d] = 0.0f;

                /* Pass 1: running maximum of the scaled attention scores.
                 * Only tokens j < L are touched; unoccupied cache slots and
                 * -1 table padding are never dereferenced. */
                float m = 0.0f;
                int any = 0;

                for (int64_t j = 0; j < L; ++j) {
                    const uint64_t tbl = (uint64_t)j / BSZ;
                    if (tbl >= MB)
                        break; /* table exhausted (monotonic in j) */
                    const int32_t blk = block_table[b * MB + tbl];
                    if (blk < 0 || (uint64_t)blk >= NBLK)
                        continue; /* unused padding entry: no token here */
                    const uint64_t slot = (uint64_t)j % BSZ;
                    const float *kp =
                        kcache + (((uint64_t)blk * Hkv + kvh) * BSZ + slot) * DKk;
                    float s = 0.0f;
                    for (uint64_t d = 0; d < hd; ++d)
                        s += qp[d] * kp[d];
                    s *= scale;
                    if (!any || s > m) {
                        m = s;
                        any = 1;
                    }
                }

                if (!any)
                    continue; /* empty sequence: output stays zero */

                /* Pass 2: exp(score - max), accumulate the V mixture, normalize. */
                float sum = 0.0f;

                for (int64_t j = 0; j < L; ++j) {
                    const uint64_t tbl = (uint64_t)j / BSZ;
                    if (tbl >= MB)
                        break;
                    const int32_t blk = block_table[b * MB + tbl];
                    if (blk < 0 || (uint64_t)blk >= NBLK)
                        continue;
                    const uint64_t slot = (uint64_t)j % BSZ;
                    const float *kp =
                        kcache + (((uint64_t)blk * Hkv + kvh) * BSZ + slot) * DKk;
                    float s = 0.0f;
                    for (uint64_t d = 0; d < hd; ++d)
                        s += qp[d] * kp[d];
                    s *= scale;

                    const float w = expf(s - m);
                    sum += w;

                    const float *vp =
                        vcache + (((uint64_t)blk * Hkv + kvh) * BSZ + slot) * DKv;
                    for (uint64_t d = 0; d < hd; ++d)
                        op[d] += w * vp[d];
                }

                if (sum > 0.0f) {
                    for (uint64_t d = 0; d < D; ++d)
                        op[d] /= sum;
                }
            }
        }
    }
}
