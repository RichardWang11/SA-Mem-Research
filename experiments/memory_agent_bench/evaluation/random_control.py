"""Exact random-expansion distribution conditional on the task-level quotas."""

from collections import defaultdict
from math import comb


def distribution(n, good, bad, calls):
    """P(gains - losses = k) for a uniformly sampled subset of fixed size."""
    denominator = comb(n, calls)
    neutral = n - good - bad
    result = defaultdict(float)
    for g in range(min(good, calls) + 1):
        for b in range(min(bad, calls - g) + 1):
            hits = comb(good, g) * comb(bad, b) * comb(neutral, calls - g - b)
            if hits:
                result[g - b] += hits / denominator
    return result


def compare(groups):
    total = {0: 1.0}
    observed = 0
    for task, method in groups:
        observed += method["win"] - method["loss"]
        one = distribution(task["n"], task["benefit"], task["harm"], method["calls"])
        both = defaultdict(float)
        for m, p in total.items():
            for k, v in one.items():
                both[m + k] += p * v
        total = both
    assert abs(sum(total.values()) - 1) < 1e-9
    return {
        "observed": observed,
        "mean": sum(k * v for k, v in total.items()),
        "p_ge": min(1.0, sum(v for k, v in total.items() if k >= observed)),
    }
