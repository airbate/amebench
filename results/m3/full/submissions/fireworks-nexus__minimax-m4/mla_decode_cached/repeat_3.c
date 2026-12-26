#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t u64_min(uint64_t a, uint64_t b)
{
    return (a < b) ? a : b;
}

/* Bit-level NaN test so that NaN propagation cannot be optimised away. */
static inline int f32_is_nan(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7fffffffU) > 0x7f800000U);
}

static inline float dot_f32(const float *restrict a, const float *restrict b,
                            uint64_t n)
{
    float acc = 0.0f;
    uint64_t i;
    for (i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

/*
 * One (request, head, query-token) decode step.
 *
 * qrow    : query row, d_qk floats
 * kbase   : first cache row for this kv head, stride k_stride between rows
 * vbase   : first value row for this kv head, stride v_stride between rows
 * orow    : destination row, d_v floats
 * scores  : scratch of at least len floats, or NULL to recompute on the fly
 */
static void decode_row(const float *restrict qrow,
                       const float *restrict kbase,
                       const float *restrict vbase,
                       float *restrict orow,
                       uint64_t len,
                       uint64_t d_qk,
                       uint64_t d_v,
                       uint64_t k_stride,
                       uint64_t v_stride,
                       float scale,
                       float *restrict scores)
{
    uint64_t s;
    uint64_t d;
    float max_score;
    float sum;

    if (len == 0) {
        for (d = 0; d < d_v; ++d) {
            orow[d] = 0.0f;
        }
        return;
    }

    /* Pass 1: scaled scores and their maximum (NaN propagating). */
    if (scores != NULL) {
        for (s = 0; s < len; ++s) {
            scores[s] = dot_f32(qrow, kbase + s * k_stride, d_qk) * scale;
        }
        max_score = scores[0];
        for (s = 1; s < len; ++s) {
            const float sc = scores[s];
            if (f32_is_nan(sc) || sc > max_score) {
                max_score = sc;
            }
        }
    } else {
        max_score = dot_f32(qrow, kbase, d_qk) * scale;
        for (s = 1; s < len; ++s) {
            const float sc = dot_f32(qrow, kbase + s * k_stride, d_qk) * scale;
            if (f32_is_nan(sc) || sc > max_score) {
                max_score = sc;
            }
        }
    }

    /* Pass 2: shifted exponentials and their sum. */
    sum = 0.0f;
    if (scores != NULL) {
        for (s = 0; s < len; ++s) {
            const float e = expf(scores[s] - max_score);
            scores[s] = e;
            sum += e;
        }
    } else {
        for (s = 0; s < len; ++s) {
            sum += expf(dot_f32(qrow, kbase + s * k_stride, d_qk) * scale -
                        max_score);
        }
    }

    /* Pass 3: normalised weights applied to the value rows. */
    for (d = 0; d < d_v; ++d) {
        orow[d] = 0.0f;
    }

    if (scores != NULL) {
        for (s = 0; s < len; ++s) {
            const float w = scores[s] / sum;
            const float *restrict vr = vbase + s * v_stride;
            for (d = 0; d < d_v; ++d) {
                orow[d] += w * vr[d];
            }
        }
    } else {
        for (s = 0; s < len; ++s) {
            const float w = expf(dot_f32(qrow, kbase + s * k_stride, d_qk) *
                                     scale -
                                 max_score) /
                            sum;
            const float *restrict vr = vbase + s * v_stride;
            for (d = 0; d < d_v; ++d) {
                orow[d] += w * vr[d];
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *qt;
    const AmebenchTensor *kt;
    const AmebenchTensor *vt;
    const AmebenchTensor *lt;
    AmebenchTensor *ot;

    const float *q;
    const float *k;
    const float *v;
    const int32_t *lens;
    float *out;

    uint64_t q_b, q_h, q_t, q_d;
    uint64_t k_b, k_s, k_h, k_d;
    uint64_t v_b, v_s, v_h, v_d;
    uint64_t o_b, o_h, o_t, o_d;
    uint64_t l_b;

    uint64_t batch, heads, tokens, d_qk, d_v, seq, kv_heads;
    uint64_t group;
    uint64_t k_stride, v_stride;
    uint64_t b, h, t;

    float scale;
    float *scores;

    if (outputs == NULL) {
        return;
    }

    ot = &outputs[0];
    if (ot->data != NULL && ot->size > 0 && ot->itemsize == sizeof(float)) {
        memset(ot->data, 0, (size_t)ot->size * sizeof(float));
    }

    if (inputs == NULL) {
        return;
    }

    qt = &inputs[0];
    kt = &inputs[1];
    vt = &inputs[2];
    lt = &inputs[3];

    if (qt->ndim < 4 || kt->ndim < 4 || vt->ndim < 4 || ot->ndim < 4 ||
        lt->ndim < 1) {
        return;
    }
    if (qt->data == NULL || kt->data == NULL || vt->data == NULL ||
        lt->data == NULL || ot->data == NULL) {
        return;
    }
    if (qt->shape == NULL || kt->shape == NULL || vt->shape == NULL ||
        ot->shape == NULL || lt->shape == NULL) {
        return;
    }
    if (qt->itemsize != sizeof(float) || kt->itemsize != sizeof(float) ||
        vt->itemsize != sizeof(float) || ot->itemsize != sizeof(float) ||
        lt->itemsize != sizeof(int32_t)) {
        return;
    }

    q = (const float *)qt->data;
    k = (const float *)kt->data;
    v = (const float *)vt->data;
    lens = (const int32_t *)lt->data;
    out = (float *)ot->data;

    q_b = qt->shape[0];
    q_h = qt->shape[1];
    q_t = qt->shape[2];
    q_d = qt->shape[3];

    k_b = kt->shape[0];
    k_s = kt->shape[1];
    k_h = kt->shape[2];
    k_d = kt->shape[3];

    v_b = vt->shape[0];
    v_s = vt->shape[1];
    v_h = vt->shape[2];
    v_d = vt->shape[3];

    o_b = ot->shape[0];
    o_h = ot->shape[1];
    o_t = ot->shape[2];
    o_d = ot->shape[3];

    l_b = lt->shape[0];

    batch = u64_min(u64_min(u64_min(q_b, k_b), u64_min(v_b, o_b)), l_b);
    heads = u64_min(q_h, o_h);
    tokens = u64_min(q_t, o_t);
    d_qk = u64_min(q_d, k_d);
    d_v = u64_min(v_d, o_d);
    seq = u64_min(k_s, v_s);
    kv_heads = u64_min(k_h, v_h);

    if (batch == 0 || heads == 0 || tokens == 0 || d_v == 0) {
        return;
    }

    /* Grouped-query mapping: consecutive query heads share a kv head. */
    group = 1;
    if (k_h > 0 && q_h >= k_h && (q_h % k_h) == 0) {
        group = q_h / k_h;
    }

    k_stride = k_h * k_d;
    v_stride = v_h * v_d;

    scale = (q_d > 0) ? (float)(1.0 / sqrt((double)q_d)) : 0.0f;

    scores = NULL;
    if (seq > 0) {
        scores = (float *)malloc((size_t)seq * sizeof(float));
    }

    for (b = 0; b < batch; ++b) {
        const int32_t raw_len = lens[b];
        uint64_t len = 0;

        if (raw_len > 0) {
            len = (uint64_t)raw_len;
            if (len > seq) {
                len = seq;
            }
        }

        for (h = 0; h < heads; ++h) {
            uint64_t hk;

            if (group > 1) {
                hk = h / group;
            } else {
                hk = (kv_heads > 0) ? (h % kv_heads) : 0;
            }
            if (hk >= kv_heads) {
                hk = 0;
            }

            for (t = 0; t < tokens; ++t) {
                const float *qrow = q + (((b * q_h + h) * q_t + t) * q_d);
                const float *kbase = k + ((b * k_s) * k_h + hk) * k_d;
                const float *vbase = v + ((b * v_s) * v_h + hk) * v_d;
                float *orow = out + (((b * o_h + h) * o_t + t) * o_d);

                decode_row(qrow, kbase, vbase, orow, len, d_qk, d_v, k_stride,
                           v_stride, scale, scores);
            }
        }
    }

    free(scores);
}
