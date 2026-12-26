#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * mla_decode_cached -- cached MLA-shaped decode attention.
 *
 *   q       [B, H, T, Dq]  fp32   (nope + rope components already applied)
 *   k_cache [B, S, H, Dq]  fp32
 *   v_cache [B, S, H, Dv]  fp32
 *   lengths [B]            int32  (only cache rows [0, lengths[b]) take
 *                                 part for request b)
 *   out     [B, H, T, Dv]  fp32
 *
 * For every query vector:
 *     s_j = (1/sqrt(Dq)) * <q, k_j>        for j in [0, lengths[b])
 *     p   = stable_softmax(s)
 *     out = sum_j p_j * v_j
 *
 * The scale is derived from the runtime head width q.shape[-1]
 * (1/sqrt(192) at the full shape, 1/sqrt(8) at the public shape).
 * Cache rows at or beyond lengths[b] are never read, so no NaN
 * masking is required; a request with lengths[b] <= 0 yields zeros.
 * All arithmetic uses FP64 accumulators over the FP32 inputs (at least
 * the declared FP32 accumulation precision) and results are stored as
 * FP32.  Softmax uses the online running-max formulation, which is
 * numerically stable and never overflows.
 */

#define ACC_STACK_ELEMS 256

static uint64_t uimin(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *qt, *kt, *vt, *lt, *ot;
    const float *q, *kc, *vc;
    const int32_t *lens;
    float *out;
    uint64_t B, H, T, Dq, S, Hk, Hv, Dv;
    uint64_t Bm, Hm, Tm, Dm;
    uint64_t b, h, t, d, j;
    double scale;
    double acc_stack[ACC_STACK_ELEMS];
    double *acc;

    if (!inputs || !outputs)
        return;

    qt = &inputs[0];
    kt = &inputs[1];
    vt = &inputs[2];
    lt = &inputs[3];
    ot = &outputs[0];

    if (!qt || !kt || !vt || !lt || !ot)
        return;
    if (!qt->data || !kt->data || !vt->data || !lt->data || !ot->data)
        return;
    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 ||
        ot->ndim != 4 || lt->ndim != 1)
        return;
    if (qt->itemsize != 4 || kt->itemsize != 4 || vt->itemsize != 4 ||
        ot->itemsize != 4 || lt->itemsize != 4)
        return;

    q    = (const float *)qt->data;
    kc   = (const float *)kt->data;
    vc   = (const float *)vt->data;
    lens = (const int32_t *)lt->data;
    out  = (float *)ot->data;

    B  = qt->shape[0];
    H  = qt->shape[1];
    T  = qt->shape[2];
    Dq = qt->shape[3];

    S  = kt->shape[1];
    Hk = kt->shape[2];
    Hv = vt->shape[2];
    Dv = vt->shape[3];

    /* Q and K must share the feature width for the dot product. */
    if (kt->shape[3] != Dq)
        return;

    /* Loop bounds: intersection of the corresponding tensor dimensions. */
    Bm = uimin(uimin(B, kt->shape[0]), uimin(vt->shape[0], ot->shape[0]));
    Hm = uimin(uimin(H, uimin(Hk, Hv)), ot->shape[1]);
    Tm = uimin(T, ot->shape[2]);
    Dm = uimin(Dv, ot->shape[3]);

    scale = (Dq > 0) ? (1.0 / sqrt((double)Dq)) : 0.0;

    if (Dv <= (uint64_t)ACC_STACK_ELEMS) {
        acc = acc_stack;
    } else {
        acc = (double *)malloc((size_t)Dv * sizeof(double));
        if (!acc)
            return;
    }

    for (b = 0; b < Bm; b++) {
        uint64_t L = 0;

        /* Only cache rows [0, L) participate for this request. */
        if (b < lt->shape[0]) {
            int64_t lv = (int64_t)lens[b];
            if (lv > 0) {
                L = (uint64_t)lv;
                if (L > S)
                    L = S;
            }
        }

        for (h = 0; h < Hm; h++) {
            for (t = 0; t < Tm; t++) {
                const float *qrow = q + ((b * H + h) * T + t) * Dq;
                float *orow = out +
                    ((b * ot->shape[1] + h) * ot->shape[2] + t) * ot->shape[3];
                double m = 0.0;
                double sum = 0.0;
                int have = 0;

                if (L == 0 || Dm == 0) {
                    for (d = 0; d < Dm; d++)
                        orow[d] = 0.0f;
                    continue;
                }

                for (d = 0; d < Dm; d++)
                    acc[d] = 0.0;

                for (j = 0; j < L; j++) {
                    const float *krow = kc + ((b * S + j) * Hk + h) * Dq;
                    const float *vrow = vc + ((b * S + j) * Hv + h) * Dv;
                    double s = 0.0;
                    double w;

                    for (d = 0; d < Dq; d++)
                        s += (double)qrow[d] * (double)krow[d];
                    s *= scale;

                    if (!have || s > m) {
                        if (have) {
                            /* Running-max rescale (stable softmax). */
                            double c = exp(m - s);
                            sum *= c;
                            for (d = 0; d < Dm; d++)
                                acc[d] *= c;
                        }
                        m = s;
                        have = 1;
                    }

                    w = exp(s - m);
                    sum += w;
                    for (d = 0; d < Dm; d++)
                        acc[d] += w * (double)vrow[d];
                }

                if (have) {
                    double inv = 1.0 / sum;
                    for (d = 0; d < Dm; d++)
                        orow[d] = (float)(acc[d] * inv);
                } else {
                    for (d = 0; d < Dm; d++)
                        orow[d] = 0.0f;
                }
            }
        }
    }

    if (acc != acc_stack)
        free(acc);
}
