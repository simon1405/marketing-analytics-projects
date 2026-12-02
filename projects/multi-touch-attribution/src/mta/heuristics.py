"""Positional attribution baselines.

All five run on converting journeys only, so each returns credit summing to the
total number of conversions. They exist to show how little the choice between
them matters next to the choice of going algorithmic at all.
"""

from __future__ import annotations

import numpy as np

DEFAULT_HALF_LIFE_DAYS = 7.0


def heuristic_attribution(D, half_life_days=DEFAULT_HALF_LIFE_DAYS):
    """Return {model name: float[n_channel]} for the five positional rules."""
    n = len(D["channels"])
    in_conv = D["j_conv"][D["jid"]]
    c_ch = D["ch"][in_conv]
    c_jid = D["jid"][in_conv]
    c_t = D["t"][in_conv]

    uj, pos = np.unique(c_jid, return_inverse=True)
    length = np.bincount(pos, minlength=len(uj)).astype(float)
    counts = length.astype(int)
    order = np.arange(len(pos)) - np.repeat(
        np.append(0, np.cumsum(counts)[:-1]), counts)
    end_t = D["j_end_t"][uj]

    def agg(weights):
        out = np.zeros(n)
        np.add.at(out, c_ch, weights)
        return out

    def normalised(weights):
        return agg(weights / np.bincount(pos, weights=weights)[pos])

    L = length[pos]
    first = order == 0
    last = order == L - 1

    days = (end_t[pos] - c_t) / 86400.0
    decay = 0.5 ** (days / half_life_days)

    position = np.where(
        L == 1, 1.0,
        np.where(L == 2, np.where(first | last, 0.5, 0.0),
                 np.where(first | last, 0.4, 0.2 / np.maximum(L - 2, 1))))

    return {
        "First touch": agg(first.astype(float)),
        "Last touch": agg(last.astype(float)),
        "Linear": agg(1.0 / L),
        "Time decay": normalised(decay),
        "Position based": normalised(position),
    }
