#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#define GROUPS 8
#define SELECTED_GROUPS 4
#define TOP_K 8
#define GROUP_TOP 2
#define ROUTE_SCALE 2.5

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *logits = (const float *)inputs[0].data;
    const float *bias = (const float *)inputs[1].data;
    int32_t *out_indices = (int32_t *)outputs[0].data;
    float *out_weights = (float *)outputs[1].data;

    const uint64_t rows = inputs[0].shape[0];
    const uint64_t experts64 = inputs[0].shape[1];
    const size_t experts = (size_t)experts64;

    if (experts == 0 || (experts % GROUPS) != 0) {
        return;
    }

    const size_t group_size = experts / GROUPS;
    if (group_size < GROUP_TOP) {
        return;
    }

    double *sigmoid_scores = (double *)malloc(experts * sizeof(double));
    double *biased_scores = (double *)malloc(experts * sizeof(double));
    if (sigmoid_scores == NULL || biased_scores == NULL) {
        free(sigmoid_scores);
        free(biased_scores);
        return;
    }

    for (uint64_t r = 0; r < rows; ++r) {
        const float *row = logits + (size_t)r * experts;

        for (size_t e = 0; e < experts; ++e) {
            const double x = (double)row[e];
            const double s = 1.0 / (1.0 + exp(-x));
            sigmoid_scores[e] = s;
            biased_scores[e] = s + (double)bias[e];
        }

        double group_scores[GROUPS];
        for (int g = 0; g < GROUPS; ++g) {
            double top1 = -INFINITY;
            double top2 = -INFINITY;
            const size_t start = (size_t)g * group_size;
            const size_t end = start + group_size;

            for (size_t e = start; e < end; ++e) {
                const double v = biased_scores[e];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            group_scores[g] = top1 + top2;
        }

        int selected_groups[SELECTED_GROUPS];
        int group_used[GROUPS] = {0};

        for (int s = 0; s < SELECTED_GROUPS; ++s) {
            int best_group = -1;
            double best_score = -INFINITY;

            for (int g = 0; g < GROUPS; ++g) {
                if (!group_used[g] &&
                    (best_group < 0 || group_scores[g] > best_score)) {
                    best_group = g;
                    best_score = group_scores[g];
                }
            }

            selected_groups[s] = best_group;
            group_used[best_group] = 1;
        }

        unsigned char group_selected[GROUPS] = {0};
        for (int s = 0; s < SELECTED_GROUPS; ++s) {
            group_selected[selected_groups[s]] = 1;
        }

        double best_values[TOP_K];
        int32_t best_indices[TOP_K];
        for (int k = 0; k < TOP_K; ++k) {
            best_values[k] = -INFINITY;
            best_indices[k] = -1;
        }

        for (size_t e = 0; e < experts; ++e) {
            const int g = (int)(e / group_size);
            if (!group_selected[g]) {
                continue;
            }

            const double v = biased_scores[e];
            int pos = TOP_K;

            for (int k = 0; k < TOP_K; ++k) {
                if (v > best_values[k]) {
                    pos = k;
                    break;
                }
            }

            if (pos < TOP_K) {
                for (int k = TOP_K - 1; k > pos; --k) {
                    best_values[k] = best_values[k - 1];
                    best_indices[k] = best_indices[k - 1];
                }
                best_values[pos] = v;
                best_indices[pos] = (int32_t)e;
            }
        }

        double sum = 0.0;
        for (int k = 0; k < TOP_K; ++k) {
            const int32_t idx = best_indices[k];
            if (idx >= 0) {
                sum += sigmoid_scores[(size_t)idx];
            }
        }

        const size_t out_base = (size_t)r * TOP_K;
        for (int k = 0; k < TOP_K; ++k) {
            const int32_t idx = best_indices[k];
            out_indices[out_base + (size_t)k] = idx;

            if (idx >= 0 && sum != 0.0) {
                const double w =
                    (sigmoid_scores[(size_t)idx] / sum) * ROUTE_SCALE;
                out_weights[out_base + (size_t)k] = (float)w;
            } else {
                out_weights[out_base + (size_t)k] = 0.0f;
            }
        }
    }

    free(sigmoid_scores);
    free(biased_scores);
}
