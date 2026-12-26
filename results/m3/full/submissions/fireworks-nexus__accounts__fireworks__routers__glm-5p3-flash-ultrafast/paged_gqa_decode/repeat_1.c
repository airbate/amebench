#include "amebench_abi.h"

#include <math.h>
#include <stdlib.h>

/*
 * paged_gqa_decode
 *
 * Decode-style grouped-query attention over a paged KV cache.
 *
 *   q           [batch, n_heads, q_len, head_dim]            float32
 *   k_cache     [n_blocks, n_kv_heads, block_size, head_dim] float32
 *   v_cache     [n_blocks, n_kv_heads, block_size, head_dim] float32
 *   block_table [batch, max_blocks]                          int32
 *   seq_lengths [batch]                                      int32
 *   out         [batch, n_heads, q_len, head_dim]            float32
 *
 * Logical token j of request b (valid only while j < seq_lengths[b]) maps to
 *   physical block = block_table[b][j / block_size]
 *   slot           = j % block_size
 * in both caches. Query head h uses kv head h / (n_heads / n_kv_heads).
 * Scores are q.k * (1 / sqrt(head_dim)); softmax is max-subtracted and all
 * attention arithmetic is FP32. Q and K are already RoPE-transformed, and
 * -1 padding in the block table is never dereferenced because only logical
 * tokens below the sequence length are read.
 */

/* Scaled q.k dot product for logical token j of one request row. */
static float paged_qk(const float *qvec, const float *kcache,
                      const int32_t *bt_row, uint64_t j, uint64_t n_kv,
                      uint64_t kvh, uint64_t block_size, uint64_t head_dim,
                      float scale)
{
    const uint64_t phys = (uint64_t)bt_row[j / block_size];
    const uint64_t slot = j % block_size;
    const float *kptr =
        kcache + ((phys * n_kv + kvh) * block_size + slot) * head_dim;
    float acc = 0.0f;
    for (uint64_t i = 0; i < head_dim; ++i) {
        acc += qvec[i] * kptr[i];
    }
    return acc * scale;
}

/* Pointer to the value vector for logical token j of one request row. */
static const float *paged_v(const float *vcache, const int32_t *bt_row,
                            uint64_t j, uint64_t n_kv, uint64_t kvh,
                            uint64_t block_size, uint64_t head_dim)
{
    const uint64_t phys = (uint64_t)bt_row[j / block_size];
    const uint64_t slot = j % block_size;
    return vcache + ((phys * n_kv + kvh) * block_size + slot) * head_dim;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q_t  = &inputs[0];
    const AmebenchTensor *kc_t = &inputs[1];
    const AmebenchTensor *vc_t = &inputs[2];
    const AmebenchTensor *bt_t = &inputs[3];
    const AmebenchTensor *sl_t = &inputs[4];
    AmebenchTensor *out_t      = &outputs[0];

    const float   *q   = (const float *)q_t->data;
    const float   *kc  = (const float *)kc_t->data;
    const float   *vc  = (const float *)vc_t->data;
    const int32_t *bt  = (const int32_t *)bt_t->data;
    const int32_t *sl  = (const int32_t *)sl_t->data;
    float         *out = (float *)out_t->data;

    const uint64_t batch    = q_t->shape[0];
    const uint64_t n_heads  = q_t->shape[1];
    const uint64_t q_len    = q_t->shape[2];
    const uint64_t head_dim = q_t->shape[3];

    const uint64_t n_kv       = kc_t->shape[1];
    const uint64_t block_size = kc_t->shape[2];
    const uint64_t max_blocks = (bt_t->ndim > 1) ? bt_t->shape[1] : 1;
    const uint64_t max_tokens = max_blocks * block_size;

    const uint64_t group =
        (n_kv > 0) ? (n_heads / n_kv) : 0; /* query heads per kv head */
    const float scale =
        (head_dim > 0) ? (float)(1.0 / sqrt((double)head_dim)) : 0.0f;

    /* Scratch for one head's logits; NULL fallback uses an online softmax. */
    float *scores = (max_tokens > 0)
                        ? (float *)malloc((size_t)max_tokens * sizeof(float))
                        : NULL;

    for (uint64_t b = 0; b < batch; ++b) {
        int64_t len = (int64_t)sl[b];
        if (len < 0) {
            len = 0;
        }
        if ((uint64_t)len > max_tokens) {
            len = (int64_t)max_tokens;
        }
        const int32_t *bt_row = bt + b * max_blocks;

        for (uint64_t h = 0; h < n_heads; ++h) {
            uint64_t kvh = (group > 0) ? h / group : 0;
            if (n_kv > 0 && kvh >= n_kv) {
                kvh = n_kv - 1;
            }

            for (uint64_t p = 0; p < q_len; ++p) {
                const float *qvec =
                    q + ((b * n_heads + h) * q_len + p) * head_dim;
                float *ovec =
                    out + ((b * n_heads + h) * q_len + p) * head_dim;

                if (len == 0) {
                    /* No context tokens: deterministic zero output. */
                    for (uint64_t i = 0; i < head_dim; ++i) {
                        ovec[i] = 0.0f;
                    }
                    continue;
                }

                if (scores != NULL) {
                    /* Pass 1: logits and running max. */
                    float smax = -INFINITY;
                    for (uint64_t j = 0; j < (uint64_t)len; ++j) {
                        const float s = paged_qk(qvec, kc, bt_row, j, n_kv,
                                                 kvh, block_size, head_dim,
                                                 scale);
                        scores[j] = s;
                        if (s > smax) {
                            smax = s;
                        }
                    }
                    /* Pass 2: stable softmax weights (stored in scores). */
                    float denom = 0.0f;
                    for (uint64_t j = 0; j < (uint64_t)len; ++j) {
                        const float e = expf(scores[j] - smax);
                        scores[j] = e;
                        denom += e;
                    }
                    /* Pass 3: weighted gather over the paged V blocks. */
                    for (uint64_t i = 0; i < head_dim; ++i) {
                        ovec[i] = 0.0f;
                    }
                    for (uint64_t j = 0; j < (uint64_t)len; ++j) {
                        const float w = scores[j] / denom;
                        const float *vptr = paged_v(vc, bt_row, j, n_kv, kvh,
                                                    block_size, head_dim);
                        for (uint64_t i = 0; i < head_dim; ++i) {
                            ovec[i] += w * vptr[i];
                        }
                    }
                } else {
                    /* No scratch available: online (running-max) softmax. */
                    float run_max = -INFINITY;
                    float denom = 0.0f;
                    for (uint64_t i = 0; i < head_dim; ++i) {
                        ovec[i] = 0.0f;
                    }
                    for (uint64_t j = 0; j < (uint64_t)len; ++j) {
                        const float s = paged_qk(qvec, kc, bt_row, j, n_kv,
                                                 kvh, block_size, head_dim,
                                                 scale);
                        const float m_new = (s > run_max) ? s : run_max;
                        const float rescale = expf(run_max - m_new);
                        const float e = expf(s - m_new);
                        const float *vptr = paged_v(vc, bt_row, j, n_kv, kvh,
                                                    block_size, head_dim);
                        denom = denom * rescale + e;
                        for (uint64_t i = 0; i < head_dim; ++i) {
                            ovec[i] = ovec[i] * rescale + e * vptr[i];
                        }
                        run_max = m_new;
                    }
                    for (uint64_t i = 0; i < head_dim; ++i) {
                        ovec[i] /= denom;
                    }
                }
            }
        }
    }

    free(scores);
}
