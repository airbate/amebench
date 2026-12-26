#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * moe_noaux_router — DeepSeek-style sigmoid no-auxiliary-loss router with
 * grouped selection and deterministic lowest-index tie-breaking.
 *
 * Per token row of the logits tensor:
 *   1. s[e] = sigmoid(logit[e])                       (double precision)
 *   2. b[e] = s[e] + bias[e]   (biased score: selection only, never emitted)
 *   3. Experts are split into ROUTE_GROUPS contiguous groups; a group's
 *      score is the sum of its ROUTE_GROUP_TOP largest biased scores.
 *   4. The ROUTE_SELECTED_GROUPS groups with the largest scores survive;
 *      ties take the lowest group index first.
 *   5. Among experts of surviving groups, the top ROUTE_TOP_K by biased
 *      score are routed; ties take the lowest expert index first, and the
 *      selection is emitted in descending biased-score order.
 *   6. Emitted weights are the original sigmoid scores of the selected
 *      experts, normalized over the selection, multiplied by ROUTE_SCALE,
 *      computed in double and rounded to FP32.  A zero normalization sum
 *      leaves the weights at zero.
 *
 * All shapes come from the runtime tensor descriptors; only the routing
 * parameters that define this op are fixed constants.
 */

#define ROUTE_GROUPS          ((uint64_t)8)
#define ROUTE_SELECTED_GROUPS ((uint64_t)4)
#define ROUTE_GROUP_TOP       ((uint64_t)2)
#define ROUTE_TOP_K           ((uint64_t)8)   /* fallback if output shape absent */
#define ROUTE_SCALE           (2.5)

/* Logistic sigmoid in double, arranged so exp() never overflows. */
static double route_sigmoid(double x)
{
    double e;
    if (x >= 0.0)
        return 1.0 / (1.0 + exp(-x));
    e = exp(x);
    return e / (1.0 + e);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *logits_t;
    const AmebenchTensor *bias_t;
    const AmebenchTensor *idx_t;
    const AmebenchTensor *w_t;
    const float *logits;
    const float *bias;
    int32_t *out_idx;
    float *out_w;
    uint64_t ndim, E, T, K, gs, ng, nsel;
    uint64_t t, e, g, k, d;
    double *sig;
    double *biased;
    double *gscore;
    uint8_t *flag;
    uint8_t *elig;
    uint8_t *gsel;
    uint64_t *order;

    if (!inputs || !outputs)
        return;

    logits_t = &inputs[0];
    bias_t   = &inputs[1];
    idx_t    = &outputs[0];
    w_t      = &outputs[1];

    if (!logits_t->data || !bias_t->data || !idx_t->data || !w_t->data)
        return;
    if (logits_t->ndim == 0 || logits_t->shape == NULL)
        return;

    logits  = (const float *)logits_t->data;
    bias    = (const float *)bias_t->data;
    out_idx = (int32_t *)idx_t->data;
    out_w   = (float *)w_t->data;

    /* Runtime shapes: T tokens (product of leading dims), E experts (last dim). */
    ndim = logits_t->ndim;
    E = logits_t->shape[ndim - 1];
    T = 1;
    for (d = 0; d + 1 < ndim; ++d)
        T *= logits_t->shape[d];
    if (E == 0 || T == 0)
        return;

    /* Routed experts per token: last dimension of the index output. */
    K = ROUTE_TOP_K;
    if (idx_t->ndim > 0 && idx_t->shape != NULL)
        K = idx_t->shape[idx_t->ndim - 1];
    if (K == 0)
        return;

    /* Capacity checks against malformed descriptors. */
    if (bias_t->size < E || logits_t->size < T * E ||
        idx_t->size < T * K || w_t->size < T * K)
        return;

    /* Contiguous group geometry; degenerate fallback to one group when the
     * expert count does not divide evenly. */
    if (E % ROUTE_GROUPS == 0) {
        gs = E / ROUTE_GROUPS;
        ng = ROUTE_GROUPS;
        nsel = ROUTE_SELECTED_GROUPS;
    } else {
        gs = E;
        ng = 1;
        nsel = 1;
    }
    if (nsel > ng)
        nsel = ng;

    sig    = (double *)malloc(sizeof(double) * (size_t)E);
    biased = (double *)malloc(sizeof(double) * (size_t)E);
    gscore = (double *)malloc(sizeof(double) * (size_t)ng);
    flag   = (uint8_t *)malloc((size_t)E);
    elig   = (uint8_t *)malloc((size_t)E);
    gsel   = (uint8_t *)malloc((size_t)ng);
    order  = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)K);

    if (sig == NULL || biased == NULL || gscore == NULL || flag == NULL ||
        elig == NULL || gsel == NULL || order == NULL)
        goto done;

    for (t = 0; t < T; ++t) {
        const float *row = logits + (size_t)t * (size_t)E;
        int32_t *idx_row = out_idx + (size_t)t * (size_t)K;
        float *w_row = out_w + (size_t)t * (size_t)K;
        uint64_t got = 0;
        double wsum;

        /* Original sigmoid scores and biased selection scores.  The bias
         * participates in selection only, never in the emitted weights. */
        for (e = 0; e < E; ++e) {
            sig[e] = route_sigmoid((double)row[e]);
            biased[e] = sig[e] + (double)bias[e];
        }

        /* Group score = sum of the ROUTE_GROUP_TOP largest biased scores in
         * the group (lowest expert index first on ties). */
        for (g = 0; g < ng; ++g) {
            uint64_t start = g * gs;
            uint64_t end = start + gs;
            double acc = 0.0;

            memset(flag + start, 0, (size_t)gs);
            for (k = 0; k < ROUTE_GROUP_TOP; ++k) {
                uint64_t best = UINT64_MAX;
                for (e = start; e < end; ++e) {
                    if (flag[e])
                        continue;
                    if (best == UINT64_MAX || biased[e] > biased[best])
                        best = e;
                }
                if (best == UINT64_MAX)
                    break;
                flag[best] = 1;
                acc += biased[best];
            }
            gscore[g] = acc;
        }

        /* Keep the best groups: descending score, lowest group index first. */
        memset(gsel, 0, (size_t)ng);
        for (k = 0; k < nsel; ++k) {
            uint64_t best = UINT64_MAX;
            for (g = 0; g < ng; ++g) {
                if (gsel[g])
                    continue;
                if (best == UINT64_MAX || gscore[g] > gscore[best])
                    best = g;
            }
            if (best == UINT64_MAX)
                break;
            gsel[best] = 1;
        }

        /* Experts of surviving groups become selection candidates. */
        memset(elig, 0, (size_t)E);
        for (g = 0; g < ng; ++g) {
            if (gsel[g])
                memset(elig + g * gs, 1, (size_t)gs);
        }

        /* Top-K candidates by descending biased score, lowest expert index
         * first on ties; emitted in that order. */
        memset(flag, 0, (size_t)E);
        for (k = 0; k < K; ++k) {
            uint64_t best = UINT64_MAX;
            for (e = 0; e < E; ++e) {
                if (elig[e] == 0 || flag[e])
                    continue;
                if (best == UINT64_MAX || biased[e] > biased[best])
                    best = e;
            }
            if (best == UINT64_MAX)
                break;
            flag[best] = 1;
            order[got++] = best;
        }

        /* Weights: gather original sigmoid scores, normalize over the
         * selected experts, scale, round to FP32.  Zero sums stay zero. */
        wsum = 0.0;
        for (k = 0; k < got; ++k)
            wsum += sig[order[k]];

        for (k = 0; k < got; ++k) {
            double w = (wsum > 0.0) ? (sig[order[k]] / wsum * ROUTE_SCALE) : 0.0;
            idx_row[k] = (int32_t)order[k];
            w_row[k] = (float)w;
        }
        for (k = got; k < K; ++k) {
            idx_row[k] = -1;
            w_row[k] = 0.0f;
        }
    }

done:
    free(sig);
    free(biased);
    free(gscore);
    free(flag);
    free(elig);
    free(gsel);
    free(order);
}
