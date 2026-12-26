#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>
#include <stddef.h>

#define GROUPS 8
#define SELECTED_GROUPS 4
#define GROUP_TOP 2
#define ROUTE_SCALE 2.5

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *logits_t = &inputs[0];
    const AmebenchTensor *bias_t = &inputs[1];
    AmebenchTensor *idx_t = &outputs[0];
    AmebenchTensor *w_t = &outputs[1];

    size_t rows;
    size_t experts;
    if (logits_t->ndim >= 2) {
        rows = (size_t)logits_t->shape[0];
        experts = (size_t)logits_t->shape[1];
    } else {
        rows = 1;
        experts = (size_t)logits_t->size;
    }

    size_t top_k = 8;
    if (idx_t->ndim >= 2) {
        top_k = (size_t)idx_t->shape[1];
    }
    if (top_k == 0) {
        top_k = 8;
    }
    if (rows == 0 || experts == 0) {
        return;
    }

    const float *logits = (const float *)logits_t->data;
    const float *bias = (const float *)bias_t->data;
    int32_t *out_idx = (int32_t *)idx_t->data;
    float *out_w = (float *)w_t->data;

    double *scores = (double *)malloc(experts * sizeof(double));
    double *biased = (double *)malloc(experts * sizeof(double));
    double *group_scores = (double *)malloc(GROUPS * sizeof(double));
    int *selected_group = (int *)malloc(GROUPS * sizeof(int));
    int *group_of = (int *)malloc(experts * sizeof(int));
    int *chosen = (int *)malloc(top_k * sizeof(int));

    if (!scores || !biased || !group_scores || !selected_group || !group_of || !chosen) {
        free(scores);
        free(biased);
        free(group_scores);
        free(selected_group);
        free(group_of);
        free(chosen);
        return;
    }

    for (int g = 0; g < GROUPS; ++g) {
        size_t start = ((size_t)g * experts) / GROUPS;
        size_t end = ((size_t)(g + 1) * experts) / GROUPS;
        for (size_t e = start; e < end; ++e) {
            group_of[e] = g;
        }
    }

    for (size_t r = 0; r < rows; ++r) {
        const float *row = logits + r * experts;

        for (size_t e = 0; e < experts; ++e) {
            double x = (double)row[e];
            double s = 1.0 / (1.0 + exp(-x));
            scores[e] = s;
            biased[e] = s + (double)bias[e];
        }

        for (int g = 0; g < GROUPS; ++g) {
            size_t start = ((size_t)g * experts) / GROUPS;
            size_t end = ((size_t)(g + 1) * experts) / GROUPS;
            size_t cnt = end - start;

            double top1 = -INFINITY;
            double top2 = -INFINITY;

            for (size_t e = start; e < end; ++e) {
                double v = biased[e];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }

            if (cnt >= GROUP_TOP) {
                group_scores[g] = top1 + top2;
            } else if (cnt == 1) {
                group_scores[g] = top1;
            } else {
                group_scores[g] = -INFINITY;
            }
            selected_group[g] = 0;
        }

        for (int s = 0; s < SELECTED_GROUPS; ++s) {
            int best_g = -1;
            double best_score = -INFINITY;

            for (int g = 0; g < GROUPS; ++g) {
                if (selected_group[g]) {
                    continue;
                }
                double sc = group_scores[g];
                if (best_g < 0 || sc > best_score ||
                    (sc == best_score && g < best_g)) {
                    best_g = g;
                    best_score = sc;
                }
            }

            if (best_g < 0) {
                break;
            }
            selected_group[best_g] = 1;
        }

        int chosen_count = 0;
        for (size_t k = 0; k < top_k; ++k) {
            int best_e = -1;
            double best_score = -INFINITY;

            for (size_t e = 0; e < experts; ++e) {
                if (!selected_group[group_of[e]]) {
                    continue;
                }

                int already = 0;
                for (int j = 0; j < chosen_count; ++j) {
                    if (chosen[j] == (int)e) {
                        already = 1;
                        break;
                    }
                }
                if (already) {
                    continue;
                }

                double v = biased[e];
                if (best_e < 0 || v > best_score ||
                    (v == best_score && (int)e < best_e)) {
                    best_e = (int)e;
                    best_score = v;
                }
            }

            if (best_e < 0) {
                break;
            }
            chosen[chosen_count++] = best_e;
        }

        double sum = 0.0;
        for (int j = 0; j < chosen_count; ++j) {
            sum += scores[chosen[j]];
        }

        size_t base = r * top_k;
        for (size_t k = 0; k < top_k; ++k) {
            if ((int)k < chosen_count) {
                int e = chosen[k];
                out_idx[base + k] = (int32_t)e;
                double w = (sum > 0.0) ? (scores[e] / sum) * ROUTE_SCALE : 0.0;
                out_w[base + k] = (float)w;
            } else {
                out_idx[base + k] = -1;
                out_w[base + k] = 0.0f;
            }
        }
    }

    free(scores);
    free(biased);
    free(group_scores);
    free(selected_group);
    free(group_of);
    free(chosen);
}
