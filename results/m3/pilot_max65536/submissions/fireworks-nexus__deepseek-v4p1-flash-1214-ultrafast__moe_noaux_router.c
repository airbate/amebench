#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define GROUPS 8
#define SELECTED_GROUPS 4
#define TOP_K 8
#define GROUP_TOP 2
#define ROUTE_SCALE 2.5

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *logits = (const float *)inputs[0].data;
    const float *bias = (const float *)inputs[1].data;
    int32_t *out_idx = (int32_t *)outputs[0].data;
    float *out_w = (float *)outputs[1].data;

    const uint64_t rows = inputs[0].shape[0];
    const uint64_t experts_u = inputs[0].shape[1];
    const int n_experts = (int)experts_u;

    double *sig = (double *)malloc((size_t)n_experts * sizeof(double));
    double *biased = (double *)malloc((size_t)n_experts * sizeof(double));
    int *candidates = (int *)malloc((size_t)n_experts * sizeof(int));

    if (!sig || !biased || !candidates) {
        free(sig);
        free(biased);
        free(candidates);
        return;
    }

    for (uint64_t r = 0; r < rows; ++r) {
        const float *row_logits = logits + r * experts_u;

        for (int e = 0; e < n_experts; ++e) {
            const double x = (double)row_logits[e];
            const double s = 1.0 / (1.0 + exp(-x));
            sig[e] = s;
            biased[e] = s + (double)bias[e];
        }

        double group_score[GROUPS];
        for (int g = 0; g < GROUPS; ++g) {
            const int start = (int)(((uint64_t)g * experts_u) / GROUPS);
            const int end = (int)(((uint64_t)(g + 1) * experts_u) / GROUPS);

            double best1 = -INFINITY;
            double best2 = -INFINITY;
            int count = 0;

            for (int e = start; e < end; ++e) {
                const double v = biased[e];
                if (count == 0 || v > best1) {
                    best2 = best1;
                    best1 = v;
                } else if (count == 1 || v > best2) {
                    best2 = v;
                }
                ++count;
            }

            if (count == 0) {
                group_score[g] = -INFINITY;
            } else if (count == 1) {
                group_score[g] = best1;
            } else {
                group_score[g] = best1 + best2;
            }
        }

        int group_order[GROUPS];
        for (int g = 0; g < GROUPS; ++g) {
            group_order[g] = g;
        }

        for (int i = 0; i < GROUPS; ++i) {
            int best = i;
            for (int j = i + 1; j < GROUPS; ++j) {
                const int gj = group_order[j];
                const int gb = group_order[best];
                if (group_score[gj] > group_score[gb] ||
                    (group_score[gj] == group_score[gb] && gj < gb)) {
                    best = j;
                }
            }
            if (best != i) {
                const int tmp = group_order[i];
                group_order[i] = group_order[best];
                group_order[best] = tmp;
            }
        }

        int selected_group[GROUPS];
        for (int g = 0; g < GROUPS; ++g) {
            selected_group[g] = 0;
        }

        const int n_selected_groups =
            (SELECTED_GROUPS < GROUPS) ? SELECTED_GROUPS : GROUPS;
        for (int i = 0; i < n_selected_groups; ++i) {
            selected_group[group_order[i]] = 1;
        }

        int cand_count = 0;
        for (int g = 0; g < GROUPS; ++g) {
            if (!selected_group[g]) {
                continue;
            }
            const int start = (int)(((uint64_t)g * experts_u) / GROUPS);
            const int end = (int)(((uint64_t)(g + 1) * experts_u) / GROUPS);
            for (int e = start; e < end; ++e) {
                candidates[cand_count++] = e;
            }
        }

        for (int i = 0; i < cand_count; ++i) {
            int best = i;
            for (int j = i + 1; j < cand_count; ++j) {
                const int ej = candidates[j];
                const int eb = candidates[best];
                if (biased[ej] > biased[eb] ||
                    (biased[ej] == biased[eb] && ej < eb)) {
                    best = j;
                }
            }
            if (best != i) {
                const int tmp = candidates[i];
                candidates[i] = candidates[best];
                candidates[best] = tmp;
            }
        }

        int selected[TOP_K];
        const int n_selected = (cand_count < TOP_K) ? cand_count : TOP_K;
        for (int i = 0; i < n_selected; ++i) {
            selected[i] = candidates[i];
        }
        for (int i = n_selected; i < TOP_K; ++i) {
            selected[i] = -1;
        }

        double sum = 0.0;
        for (int i = 0; i < n_selected; ++i) {
            sum += sig[selected[i]];
        }

        const uint64_t out_base = r * (uint64_t)TOP_K;
        for (int i = 0; i < TOP_K; ++i) {
            if (i < n_selected) {
                const int e = selected[i];
                out_idx[out_base + (uint64_t)i] = (int32_t)e;

                double w = 0.0;
                if (sum != 0.0) {
                    w = (sig[e] / sum) * ROUTE_SCALE;
                }
                out_w[out_base + (uint64_t)i] = (float)w;
            } else {
                out_idx[out_base + (uint64_t)i] = -1;
                out_w[out_base + (uint64_t)i] = 0.0f;
            }
        }
    }

    free(sig);
    free(biased);
    free(candidates);
}
