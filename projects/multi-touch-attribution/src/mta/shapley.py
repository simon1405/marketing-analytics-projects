"""Exact Shapley value attribution.

A journey's distinct channels form a coalition; order is discarded. The
characteristic function is

    v(S) = credit from journeys whose channels all lie inside S

computed for all 2**n coalitions by a subset-sum (zeta) transform, then averaged
over every ordering in closed form. With five channels this is 32 coalitions and
120 orderings, so no sampling is needed.

Efficiency holds by construction: the values sum to v(full set), the total
credit. That identity is the cheapest available check on this code.
"""

from __future__ import annotations

from math import factorial

import numpy as np


def subset_sum(values, n):
    """Zeta transform: out[S] = sum of values[T] over every T that is a subset of S."""
    out = np.asarray(values, float).copy()
    for i in range(n):
        bit = 1 << i
        for s in range(1 << n):
            if s & bit:
                out[s] += out[s ^ bit]
    return out


def mask_totals(D, values, n, weights=None):
    """Aggregate a per-journey quantity by the journey's channel bitmask."""
    w = values if weights is None else values * weights
    return np.bincount(D["j_mask"], weights=w, minlength=1 << n)


def shapley_values(by_mask, n):
    """Exact Shapley value per channel from credit aggregated by bitmask."""
    v = subset_sum(by_mask, n)
    phi = np.zeros(n)
    for k in range(n):
        bit = 1 << k
        for s in range(1 << n):
            if s & bit:
                continue
            size = bin(s).count("1")
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            phi[k] += weight * (v[s | bit] - v[s])
    return phi
