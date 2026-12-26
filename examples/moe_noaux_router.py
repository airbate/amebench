import numpy as np


def ranked(scores, candidates):
    return sorted(candidates, key=lambda index: (-float(scores[index]), index))


def kernel(logits, bias):
    original = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -700.0, 700.0)))
    biased = original + bias.astype(np.float64)[None, :]
    tokens, experts = logits.shape
    group_size = experts // 8
    all_indices = np.empty((tokens, 8), dtype=np.int32)
    all_weights = np.empty((tokens, 8), dtype=np.float32)
    for token in range(tokens):
        group_scores = []
        for group in range(8):
            members = list(range(group * group_size, (group + 1) * group_size))
            top_two = ranked(biased[token], members)[:2]
            group_scores.append(sum(float(biased[token, index]) for index in top_two))
        groups = ranked(group_scores, list(range(8)))[:4]
        candidates = [index for group in groups
                      for index in range(group * group_size, (group + 1) * group_size)]
        chosen = ranked(biased[token], candidates)[:8]
        weights = original[token, chosen]
        weight_sum = np.sum(weights)
        if weight_sum != 0.0:
            weights = weights / weight_sum
        all_indices[token] = chosen
        all_weights[token] = weights * 2.5
    return all_indices, all_weights
