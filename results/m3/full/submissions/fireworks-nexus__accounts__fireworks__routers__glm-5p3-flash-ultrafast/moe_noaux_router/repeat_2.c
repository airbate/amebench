/*
 * amebench task: moe_noaux_router
 *
 * DeepSeek-style sigmoid no-auxiliary-loss router with grouped top-k
 * selection, targeting riscv64.
 *
 * Per row of the logits matrix:
 *   1. s_e = sigmoid(logit_e), computed as a scalar FP64 sequence
 *      (1 / (1 + exp(-x))) matching the oracle.
 *   2. b_e = s_e + bias_e  (bias affects selection only).
 *   3. Group score = sum of the GROUP_TOP largest biased scores within
 *      the contiguous group, lowest index first on ties.
 *   4. Keep the SELECTED_GROUPS groups with the largest scores
 *      (descending, ties -> lowest group index).
 *   5. Keep the TOP_K experts inside the kept groups by biased score
 *      (descending, ties -> lowest expert index).
 *   6. weight_i = s_i / sum_s * ROUTE_SCALE, accumulated in FP64 and
 *      rounded once to FP32; a zero sum yields zero weights.
 *
 * All selection comparisons run in FP64 on the same scalar sequence the
 * oracle uses, so exact ties (identical logits/bias values) resolve
 * identically under the lowest-index policy.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Fixed parameters of the moe_noaux_router contract. */
#define ROUTER_N_GROUPS  8u
#define ROUTER_SELECTED  4u
#define ROUTER_GROUP_TOP 2
#define ROUTER_SCALE     2.5

static double router_sigmoid(double x) {
    /* Same scalar FP64 sequence as the oracle.  For very negative x the
       exp overflows to +inf and the quotient correctly underflows to 0. */
    return 1.0 / (1.0 + exp(-x));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *logits_t = &inputs[0];
    const AmebenchTensor *bias_t   = &inputs[1];
    AmebenchTensor *idx_t          = &outputs[0];
    AmebenchTensor *wgt_t          = &outputs[1];

    if (!logits_t || !bias_t || !idx_t || !wgt_t) return;

    const float *logits = (const float *)logits_t->data;
    const float *bias   = (const float *)bias_t->data;
    int32_t *out_idx    = (int32_t *)idx_t->data;
    float *out_wgt      = (float *)wgt_t->data;
    if (!logits || !bias || !out_idx || !out_wgt) return;

    /* Runtime shapes: logits is [rows, n_experts]; leading dimensions are
       folded into the batch (rows).  No shape is hard-coded. */
    uint64_t nd = logits_t->ndim;
    if (nd == 0) return;
    uint64_t n_experts = logits_t->shape[nd - 1];
    uint64_t rows = 1;
    for (uint64_t d = 0; d + 1 < nd; ++d) rows *= logits_t->shape[d];
    if (rows == 0 || n_experts == 0) return;

    if (idx_t->ndim == 0) return;
    uint64_t top_k = idx_t->shape[idx_t->ndim - 1];

    uint64_t n_groups = ROUTER_N_GROUPS;
    uint64_t group_size = n_experts / n_groups;
    if (group_size == 0) group_size = 1;
    uint64_t n_sel_groups = ROUTER_SELECTED;
    if (n_sel_groups > n_groups) n_sel_groups = n_groups;

    double *sig         = (double *)malloc((size_t)n_experts * sizeof(double));
    double *biased      = (double *)malloc((size_t)n_experts * sizeof(double));
    double *group_score = (double *)malloc((size_t)n_groups * sizeof(double));
    unsigned char *expert_ok     = (unsigned char *)malloc((size_t)n_experts);
    unsigned char *expert_chosen = (unsigned char *)malloc((size_t)n_experts);
    unsigned char *slot_used     = (unsigned char *)malloc((size_t)group_size);
    unsigned char *group_chosen  = (unsigned char *)malloc((size_t)n_groups);
    uint64_t *sel =
        (uint64_t *)malloc((size_t)(top_k ? top_k : 1u) * sizeof(uint64_t));

    if (!sig || !biased || !group_score || !expert_ok || !expert_chosen ||
        !slot_used || !group_chosen || !sel) {
        free(sig);          free(biased);        free(group_score);
        free(expert_ok);    free(expert_chosen); free(slot_used);
        free(group_chosen); free(sel);
        for (uint64_t i = 0; i < idx_t->size; ++i) out_idx[i] = 0;
        for (uint64_t i = 0; i < wgt_t->size; ++i) out_wgt[i] = 0.0f;
        return;
    }

    for (uint64_t row = 0; row < rows; ++row) {
        const float *x = logits + row * n_experts;

        /* FP64 sigmoid scores and biased selection scores. */
        for (uint64_t e = 0; e < n_experts; ++e) {
            double s = router_sigmoid((double)x[e]);
            sig[e] = s;
            biased[e] = s + (double)bias[e];
        }

        /* Group score: sum of the GROUP_TOP largest biased scores in the
           group, lowest index first on ties. */
        for (uint64_t g = 0; g < n_groups; ++g) {
            uint64_t start = g * group_size;
            if (start >= n_experts) {
                group_score[g] = -INFINITY; /* empty group never wins */
                continue;
            }
            uint64_t count = group_size;
            if (start + count > n_experts) count = n_experts - start;
            memset(slot_used, 0, (size_t)count);
            double sum = 0.0;
            for (int t = 0; t < ROUTER_GROUP_TOP; ++t) {
                uint64_t best = count; /* sentinel */
                for (uint64_t j = 0; j < count; ++j) {
                    if (slot_used[j]) continue;
                    if (best == count ||
                        biased[start + j] > biased[start + best]) {
                        best = j;
                    }
                }
                if (best == count) break;
                slot_used[best] = 1u;
                sum += biased[start + best];
            }
            group_score[g] = sum;
        }

        /* Keep the top groups: descending score, lowest index on ties. */
        memset(group_chosen, 0, (size_t)n_groups);
        for (uint64_t i = 0; i < n_sel_groups; ++i) {
            uint64_t best = n_groups; /* sentinel */
            for (uint64_t g = 0; g < n_groups; ++g) {
                if (group_chosen[g]) continue;
                if (best == n_groups || group_score[g] > group_score[best]) {
                    best = g;
                }
            }
            if (best == n_groups) break;
            group_chosen[best] = 1u;
        }

        /* Candidate experts: members of the kept groups. */
        for (uint64_t e = 0; e < n_experts; ++e) {
            uint64_t g = e / group_size;
            expert_ok[e] = (g < n_groups && group_chosen[g]) ? 1u : 0u;
        }

        /* Deterministic defaults, then fill by selection. */
        for (uint64_t i = 0; i < top_k; ++i) {
            out_idx[row * top_k + i] = 0;
            out_wgt[row * top_k + i] = 0.0f;
        }

        /* Keep the top experts: descending biased score, lowest expert
           index on ties.  Iterative argmax with a strict comparison is
           exactly a stable sort by (-score, index). */
        memset(expert_chosen, 0, (size_t)n_experts);
        uint64_t n_selected = 0;
        for (uint64_t i = 0; i < top_k; ++i) {
            uint64_t best = n_experts; /* sentinel */
            for (uint64_t e = 0; e < n_experts; ++e) {
                if (!expert_ok[e] || expert_chosen[e]) continue;
                if (best == n_experts || biased[e] > biased[best]) best = e;
            }
            if (best == n_experts) break; /* fewer candidates than top_k */
            expert_chosen[best] = 1u;
            sel[n_selected++] = best;
            out_idx[row * top_k + i] = (int32_t)best;
        }

        /* Weights: original sigmoid scores (no bias), normalized over the
           selected set, scaled by the route factor; a zero sum stays
           zero.  Accumulated in FP64, emitted as FP32. */
        double sum_s = 0.0;
        for (uint64_t i = 0; i < n_selected; ++i) sum_s += sig[sel[i]];
        for (uint64_t i = 0; i < n_selected; ++i) {
            double w = 0.0;
            if (sum_s != 0.0) w = sig[sel[i]] / sum_s * ROUTER_SCALE;
            out_wgt[row * top_k + i] = (float)w;
        }
    }

    free(sig);          free(biased);        free(group_score);
    free(expert_ok);    free(expert_chosen); free(slot_used);
    free(group_chosen); free(sel);
}
