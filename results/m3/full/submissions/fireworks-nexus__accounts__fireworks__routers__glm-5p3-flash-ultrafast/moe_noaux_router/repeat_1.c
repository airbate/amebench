#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * moe_noaux_router kernel (DeepSeek-style sigmoid router, no auxiliary loss).
 *
 * Per row of logits:
 *   score_i   = sigmoid(logit_i)                 (computed in FP64)
 *   biased_i  = score_i + bias_i                 (bias affects selection only)
 *
 * The E experts are split into G contiguous groups of S = E / G experts.
 * Each group score is the sum of its group_top largest biased scores.
 * The selected_groups groups with the largest group scores are chosen
 * (ties -> lowest group index), then top_k experts are chosen among the
 * surviving groups by descending biased score (ties -> lowest expert
 * index). Outputs are emitted in that descending-biased-score order.
 *
 * Weights gather the original (unbiased) FP64 sigmoid scores of the
 * selected experts, normalize them over the selected set, multiply by
 * route_scale, and round once to FP32. A zero denominator leaves the
 * weights at zero. All internal arithmetic is FP64, matching the FP64
 * oracle sequence; only the emitted weights are FP32.
 */

#define OP_NGROUPS     ((uint64_t)8)
#define OP_SELGROUPS   ((uint64_t)4)
#define OP_GROUPTOP    ((uint64_t)2)
#define OP_ROUTE_SCALE (2.5)

static double op_sigmoid(double x)
{
    /* Numerically stable logistic function. */
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *logits;
    const float *bias;
    int32_t *out_idx;
    float *out_w;
    uint64_t E, rows, K;
    uint64_t G, S, SG, GT, Keff;
    uint64_t r, i, g, j, t;
    double *score, *biased, *gscore, *sel_score;
    unsigned char *mark, *gsel;

    if (!inputs || !outputs)
        return;
    if (!inputs[0].data || !inputs[1].data ||
        !outputs[0].data || !outputs[1].data)
        return;
    if (inputs[0].ndim == 0 || inputs[0].size == 0)
        return;

    logits  = (const float *)inputs[0].data;
    bias    = (const float *)inputs[1].data;
    out_idx = (int32_t *)outputs[0].data;
    out_w   = (float *)outputs[1].data;

    /* Experts per row and number of rows (any leading dimensions). */
    E = inputs[0].shape[inputs[0].ndim - 1];
    if (E == 0)
        return;
    rows = inputs[0].size / E;

    K = 0;
    if (outputs[0].ndim > 0)
        K = outputs[0].shape[outputs[0].ndim - 1];
    if (K == 0 || rows == 0)
        return;

    /* Group geometry: E experts split into G contiguous groups of S. */
    if (E >= OP_NGROUPS && (E % OP_NGROUPS) == 0) {
        G = OP_NGROUPS;
        S = E / G;
    } else {
        G = E; /* degenerate fallback: one expert per group */
        S = 1;
    }
    SG = OP_SELGROUPS;
    if (SG > G) SG = G;
    GT = OP_GROUPTOP;
    if (GT > S) GT = S;

    Keff = K;
    if (Keff > SG * S)
        Keff = SG * S;

    score     = (double *)malloc((size_t)E * sizeof(double));
    biased    = (double *)malloc((size_t)E * sizeof(double));
    gscore    = (double *)malloc((size_t)G * sizeof(double));
    sel_score = (double *)malloc((size_t)K * sizeof(double));
    mark      = (unsigned char *)malloc((size_t)E);
    gsel      = (unsigned char *)malloc((size_t)G);

    if (!score || !biased || !gscore || !sel_score || !mark || !gsel) {
        free(score); free(biased); free(gscore); free(sel_score);
        free(mark); free(gsel);
        return;
    }

    for (r = 0; r < rows; r++) {
        const float *lr = logits + (size_t)r * (size_t)E;
        int32_t *orow = out_idx + (size_t)r * (size_t)K;
        float *wrow = out_w + (size_t)r * (size_t)K;

        /* 1. Sigmoid scores (weight source) and biased selection scores. */
        for (i = 0; i < E; i++) {
            double v = op_sigmoid((double)lr[i]);
            score[i]  = v;
            biased[i] = v + (double)bias[i];
        }

        /* 2. Group score = sum of the group_top largest biased scores
         *    inside the group (ties resolved to lowest expert index;
         *    the sum is unaffected by which tied index is taken). */
        for (g = 0; g < G; g++) {
            uint64_t base = g * S;
            double total = 0.0;
            memset(mark, 0, (size_t)S);
            for (t = 0; t < GT; t++) {
                uint64_t best = (uint64_t)-1;
                double bv = 0.0;
                int have = 0;
                for (i = 0; i < S; i++) {
                    if (mark[i])
                        continue;
                    if (!have || biased[base + i] > bv) {
                        bv = biased[base + i];
                        best = i;
                        have = 1;
                    }
                }
                if (!have)
                    break;
                mark[best] = 1;
                total += bv;
            }
            gscore[g] = total;
        }

        /* 3. Pick selected_groups groups: descending group score, lowest
         *    group index wins ties. */
        memset(gsel, 0, (size_t)G);
        for (t = 0; t < SG; t++) {
            uint64_t best = (uint64_t)-1;
            double bv = 0.0;
            int have = 0;
            for (g = 0; g < G; g++) {
                if (gsel[g])
                    continue;
                if (!have || gscore[g] > bv) {
                    bv = gscore[g];
                    best = g;
                    have = 1;
                }
            }
            if (!have)
                break;
            gsel[best] = 1;
        }

        /* 4. Candidate experts are exactly those in the selected groups. */
        memset(mark, 0, (size_t)E);
        for (g = 0; g < G; g++) {
            uint64_t base = g * S;
            if (gsel[g]) {
                for (i = 0; i < S; i++)
                    mark[base + i] = 1;
            }
        }

        /* 5. Pick top_k experts by descending biased score; lowest expert
         *    index wins ties. Emit indices in selection (descending) order. */
        for (j = 0; j < Keff; j++) {
            uint64_t best = (uint64_t)-1;
            double bv = 0.0;
            int have = 0;
            for (i = 0; i < E; i++) {
                if (!mark[i])
                    continue;
                if (!have || biased[i] > bv) {
                    bv = biased[i];
                    best = i;
                    have = 1;
                }
            }
            if (!have)
                break;
            mark[best] = 0;
            orow[j] = (int32_t)best;
            sel_score[j] = score[best];
        }
        for (; j < K; j++) { /* unreachable for valid shapes */
            orow[j] = 0;
            sel_score[j] = 0.0;
        }

        /* 6. Weights: normalize the gathered sigmoid scores over the
         *    selected experts, apply the route scale, round to FP32.
         *    A zero denominator leaves the weights at zero. */
        {
            double sum = 0.0;
            for (j = 0; j < K; j++)
                sum += sel_score[j];
            for (j = 0; j < K; j++) {
                double w = 0.0;
                if (sum != 0.0)
                    w = (sel_score[j] / sum) * OP_ROUTE_SCALE;
                wrow[j] = (float)w;
            }
        }
    }

    free(score);
    free(biased);
    free(gscore);
    free(sel_score);
    free(mark);
    free(gsel);
}
