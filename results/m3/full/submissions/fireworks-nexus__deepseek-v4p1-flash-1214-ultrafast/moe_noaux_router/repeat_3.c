#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

static inline int better_score(double a, int ai, double b, int bi) {
    return (a > b) || (a == b && ai < bi);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *logits_t = &inputs[0];
    const AmebenchTensor *bias_t = &inputs[1];
    AmebenchTensor *idx_t = &outputs[0];
    AmebenchTensor *w_t = &outputs[1];

    const float *logits = (const float *)logits_t->data;
    const float *bias = (const float *)bias_t->data;
    int32_t *out_idx = (int32_t *)idx_t->data;
    float *out_w = (float *)w_t->data;

    uint64_t rows;
    uint64_t experts;
    if (logits_t->ndim >= 2) {
        rows = logits_t->shape[0];
        experts = logits_t->shape[1];
    } else {
        rows = 1;
        experts = logits_t->shape[0];
    }

    uint64_t top_k = 8;
    if (idx_t->ndim >= 2) {
        top_k = idx_t->shape[1];
    } else if (idx_t->ndim == 1) {
        top_k = idx_t->shape[0];
    }

    const int groups = 8;
    const int selected_groups = 4;
    const int group_top = 2;
    const double route_scale = 2.5;

    if (rows == 0 || experts == 0) {
        return;
    }
    if (experts % (uint64_t)groups != 0) {
        return;
    }

    uint64_t group_size = experts / (uint64_t)groups;
    if (group_size == 0) {
        return;
    }

    double *scores = (double *)malloc((size_t)experts * sizeof(double));
    double *biased = (double *)malloc((size_t)experts * sizeof(double));
    if (scores == NULL || biased == NULL) {
        free(scores);
        free(biased);
        return;
    }

    double group_scores[8];
    int selected_group[8];

    for (uint64_t r = 0; r < rows; ++r) {
        const float *row_logits = logits + r * experts;

        for (uint64_t e = 0; e < experts; ++e) {
            double x = (double)row_logits[e];
            double s = 1.0 / (1.0 + exp(-x));
            scores[e] = s;
            biased[e] = s + (double)bias[e];
        }

        for (int g = 0; g < groups; ++g) {
            uint64_t start = (uint64_t)g * group_size;
            uint64_t end = start + group_size;
            int best1 = -1;
            int best2 = -1;

            for (uint64_t e = start; e < end; ++e) {
                int ei = (int)e;
                if (best1 < 0 ||
                    better_score(biased[ei], ei, biased[best1], best1)) {
                    best2 = best1;
                    best1 = ei;
                } else if (best2 < 0 ||
                           better_score(biased[ei], ei, biased[best2], best2)) {
                    best2 = ei;
                }
            }

            if (best1 >= 0) {
                if (best2 >= 0 && group_top >= 2) {
                    group_scores[g] = biased[best1] + biased[best2];
                } else {
                    group_scores[g] = biased[best1];
                }
            } else {
                group_scores[g] = 0.0;
            }
        }

        for (int g = 0; g < groups; ++g) {
            selected_group[g] = 0;
        }

        for (int s = 0; s < selected_groups; ++s) {
            int best_g = -1;
            for (int g = 0; g < groups; ++g) {
                if (selected_group[g]) {
                    continue;
                }
                if (best_g < 0 ||
                    group_scores[g] > group_scores[best_g] ||
                    (group_scores[g] == group_scores[best_g] && g < best_g)) {
                    best_g = g;
                }
            }
            if (best_g >= 0) {
                selected_group[best_g] = 1;
            }
        }

        for (uint64_t k = 0; k < top_k; ++k) {
            int best_e = -1;

            for (uint64_t e = 0; e < experts; ++e) {
                int g = (int)(e / group_size);
                if (g < 0 || g >= groups || !selected_group[g]) {
                    continue;
                }

                int already = 0;
                for (uint64_t j = 0; j < k; ++j) {
                    if (out_idx[r * top_k + j] == (int32_t)e) {
                        already = 1;
                        break;
                    }
                }
                if (already) {
                    continue;
                }

                int ei = (int)e;
                if (best_e < 0 ||
                    better_score(biased[ei], ei, biased[best_e], best_e)) {
                    best_e = ei;
                }
            }

            out_idx[r * top_k + k] = (best_e >= 0) ? (int32_t)best_e : (int32_t)-1;
        }

        double sum = 0.0;
        for (uint64_t k = 0; k < top_k; ++k) {
            int32_t idx = out_idx[r * top_k + k];
            if (idx >= 0 && (uint64_t)idx < experts) {
                sum += scores[idx];
            }
        }

        for (uint64_t k = 0; k < top_k; ++k) {
            int32_t idx = out_idx[r * top_k + k];
            if (idx >= 0 && (uint64_t)idx < experts && sum != 0.0) {
                out_w[r * top_k + k] =
                    (float)((scores[idx] / sum) * route_scale);
            } else {
                out_w[r * top_k + k] = 0.0f;
            }
        }
    }

    free(scores);
    free(biased);
}
