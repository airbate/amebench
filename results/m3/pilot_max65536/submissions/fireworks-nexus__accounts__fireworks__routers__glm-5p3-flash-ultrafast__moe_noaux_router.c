#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* Fixed operator hyperparameters (moe_noaux_router contract). */
#define ROUTE_N_GROUPS        8
#define ROUTE_SELECTED_GROUPS 4
#define ROUTE_TOP_K           8
#define ROUTE_GROUP_TOP       2
#define ROUTE_SCALE           2.5

/*
 * DeepSeek-style sigmoid router without auxiliary loss.
 *
 * Per row (last tensor dimension indexes experts, leading dimensions are
 * independent rows):
 *   1. s_i = sigmoid(logits_i), computed in FP64.
 *   2. Choice score c_i = s_i + bias_i; bias affects selection only.
 *   3. Experts are split into ROUTE_N_GROUPS contiguous groups; each group
 *      score is the sum of its ROUTE_GROUP_TOP largest choice scores.
 *   4. The ROUTE_SELECTED_GROUPS groups with the highest group scores are
 *      selected: descending score, lowest group index breaks ties.
 *   5. Among experts of the selected groups, ROUTE_TOP_K experts are
 *      selected by choice score: descending, lowest expert index breaks
 *      ties.
 *   6. Outputs are emitted in selection order: expert index and weight
 *      w_j = (s_j / sum_s) * ROUTE_SCALE, where sum_s is the sum of the
 *      selected sigmoid scores.  If sum_s == 0 the weights are zero.
 *
 * All arithmetic runs in double precision to mirror the FP64 oracle; only
 * the emitted weights are rounded to FP32.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *logits = (const float *)inputs[0].data;
    const float *bias   = (const float *)inputs[1].data;
    int32_t *out_idx    = (int32_t *)outputs[0].data;
    float *out_w        = (float *)outputs[1].data;

    if (inputs[0].ndim < 1)
        return;

    const uint64_t n_experts = inputs[0].shape[inputs[0].ndim - 1];
    uint64_t n_rows = 1;
    for (uint64_t d = 0; d + 1 < inputs[0].ndim; ++d)
        n_rows *= inputs[0].shape[d];
    if (n_rows == 0 || n_experts == 0)
        return;

    const uint64_t G  = (uint64_t)ROUTE_N_GROUPS;
    const uint64_t SG = (uint64_t)ROUTE_SELECTED_GROUPS;
    const uint64_t K  = (uint64_t)ROUTE_TOP_K;
    const uint64_t GT = (uint64_t)ROUTE_GROUP_TOP;

    /* Contiguous group boundaries: an exact equal split when G divides
     * n_experts (the valid case); otherwise the remainder is spread over
     * the first groups so every expert belongs to exactly one group. */
    uint64_t gstart[ROUTE_N_GROUPS];
    uint64_t glen[ROUTE_N_GROUPS];
    {
        uint64_t base = n_experts / G;
        uint64_t rem  = n_experts % G;
        uint64_t off  = 0;
        for (uint64_t g = 0; g < G; ++g) {
            glen[g]   = base + ((g < rem) ? 1u : 0u);
            gstart[g] = off;
            off += glen[g];
        }
    }

    double *sig   = (double *)malloc((size_t)n_experts * sizeof(double));
    double *score = (double *)malloc((size_t)n_experts * sizeof(double));
    unsigned char *etaken = (unsigned char *)malloc((size_t)n_experts);
    unsigned char *gmask  = (unsigned char *)malloc((size_t)n_experts);
    if (!sig || !score || !etaken || !gmask) {
        free(sig);
        free(score);
        free(etaken);
        free(gmask);
        return;
    }

    double        gscore[ROUTE_N_GROUPS];
    unsigned char gtaken[ROUTE_N_GROUPS];
    int32_t       sel_idx[ROUTE_TOP_K];
    double        sel_sig[ROUTE_TOP_K];

    for (uint64_t r = 0; r < n_rows; ++r) {
        const float *xrow = logits + r * n_experts;

        /* FP64 sigmoid and biased choice scores. */
        for (uint64_t i = 0; i < n_experts; ++i) {
            double x = (double)xrow[i];
            double s = 1.0 / (1.0 + exp(-x));
            sig[i]   = s;
            score[i] = s + (double)bias[i];
        }

        /* Group score: sum of the GROUP_TOP largest choice scores. */
        for (uint64_t g = 0; g < G; ++g) {
            double top[ROUTE_GROUP_TOP];
            for (uint64_t t = 0; t < GT; ++t)
                top[t] = -INFINITY;
            for (uint64_t k = 0; k < glen[g]; ++k) {
                double v = score[gstart[g] + k];
                for (uint64_t t = 0; t < GT; ++t) {
                    if (v > top[t]) {
                        for (uint64_t m = GT - 1; m > t; --m)
                            top[m] = top[m - 1];
                        top[t] = v;
                        break;
                    }
                }
            }
            double gs = 0.0;
            for (uint64_t t = 0; t < GT; ++t)
                gs += top[t];
            gscore[g] = gs;
            gtaken[g] = 0;
        }

        /* Stage 1: top groups, descending score, lowest index on ties. */
        for (uint64_t j = 0; j < SG; ++j) {
            uint64_t best = G;
            double bs = 0.0;
            for (uint64_t g = 0; g < G; ++g) {
                if (gtaken[g])
                    continue;
                if (best == G || gscore[g] > bs) {
                    best = g;
                    bs = gscore[g];
                }
            }
            if (best == G)
                break;
            gtaken[best] = 1;
        }

        /* Eligibility mask for stage 2. */
        for (uint64_t g = 0; g < G; ++g) {
            for (uint64_t k = 0; k < glen[g]; ++k)
                gmask[gstart[g] + k] = gtaken[g];
        }
        for (uint64_t i = 0; i < n_experts; ++i)
            etaken[i] = 0;

        /* Stage 2: top experts among eligible ones, descending biased
         * score, lowest expert index on ties. */
        uint64_t n_sel = 0;
        for (uint64_t j = 0; j < K; ++j) {
            uint64_t best = n_experts;
            double bs = 0.0;
            for (uint64_t i = 0; i < n_experts; ++i) {
                if (!gmask[i] || etaken[i])
                    continue;
                if (best == n_experts || score[i] > bs) {
                    best = i;
                    bs = score[i];
                }
            }
            if (best == n_experts)
                break;
            etaken[best]   = 1;
            sel_idx[n_sel] = (int32_t)best;
            sel_sig[n_sel] = sig[best];
            ++n_sel;
        }

        /* Weights: normalize the gathered sigmoid scores, then scale. */
        double sum = 0.0;
        for (uint64_t j = 0; j < n_sel; ++j)
            sum += sel_sig[j];

        int32_t *orow_idx = out_idx + r * K;
        float *orow_w     = out_w + r * K;

        for (uint64_t j = 0; j < n_sel; ++j) {
            orow_idx[j] = sel_idx[j];
            orow_w[j] = (sum == 0.0)
                            ? 0.0f
                            : (float)((sel_sig[j] / sum) * ROUTE_SCALE);
        }
        for (uint64_t j = n_sel; j < K; ++j) {
            orow_idx[j] = 0;
            orow_w[j]   = 0.0f;
        }
    }

    free(sig);
    free(score);
    free(etaken);
    free(gmask);
}
