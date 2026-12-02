"""Markov chain attribution by removal effect.

States are histories of the last ``order`` channels, plus START, CONVERSION and
NULL. The absorbing chain is solved as a linear system, so the conversion
probability carries no Monte Carlo error. A channel's removal effect is the
relative fall in P(conversion) when every transition into it is rerouted to NULL.

Note that at order 1 the removal effect is invariant to collapsing repeated
touches on the same channel: a self-loop with probability p rescales a state's
remaining transitions by 1/(1-p), which is exactly the collapsed chain.
``collapse`` is kept as an option so that invariance can be asserted in tests.
"""

from __future__ import annotations

import numpy as np


class MarkovChain:
    def __init__(self, D, order=1, collapse=True):
        self.n = n = len(D["channels"])
        self.order = order
        ch, jid = D["ch"], D["jid"]

        if collapse:
            keep = np.empty(len(ch), bool)
            keep[0] = True
            keep[1:] = (ch[1:] != ch[:-1]) | (jid[1:] != jid[:-1])
            ch, jid = ch[keep], jid[keep]

        ids, hist = {}, []
        for length in range(1, order + 1):
            for combo in np.ndindex(*([n] * length)):
                ids[combo] = len(hist)
                hist.append(combo)
        self.ids, self.hist = ids, hist

        n_hist = len(hist)
        self.START, self.CONV, self.NULL = n_hist, n_hist + 1, n_hist + 2
        self.n_states = n_hist + 3
        self.last = np.array([h[-1] for h in hist] + [-1, -1, -1])

        src, dst, tj = [], [], []
        starts = np.flatnonzero(np.append(True, jid[1:] != jid[:-1]))
        ends = np.append(starts[1:], len(ch))
        for journey, (a, b) in zip(jid[starts], zip(starts, ends)):
            cur, h = self.START, ()
            for c in ch[a:b]:
                h = (h + (int(c),))[-order:]
                nxt = ids[h]
                src.append(cur)
                dst.append(nxt)
                tj.append(journey)
                cur = nxt
            src.append(cur)
            dst.append(self.CONV if D["j_conv"][journey] else self.NULL)
            tj.append(journey)

        self.src = np.asarray(src)
        self.dst = np.asarray(dst)
        self.tj = np.asarray(tj)
        self.tid = self.src * self.n_states + self.dst
        self.counts = np.bincount(
            self.tid, minlength=self.n_states ** 2).astype(float)

    def transition_counts(self, weights=None):
        """Transition counts, optionally reweighting whole journeys."""
        if weights is None:
            return self.counts
        return np.bincount(self.tid, weights=weights[self.tj],
                           minlength=self.n_states ** 2).astype(float)

    def _p_conversion(self, counts, drop=-1):
        """P(absorbed at CONVERSION | start at START), with `drop` removed."""
        S = self.n_states
        M = counts.reshape(S, S).copy()
        if drop >= 0:
            gone = self.last == drop
            M[:, self.NULL] += M[:, gone].sum(1)
            M[:, gone] = 0.0
            M[gone, :] = 0.0

        row = M.sum(1)
        row[row == 0] = 1.0
        P = M / row[:, None]

        transient = np.ones(S, bool)
        transient[self.CONV] = transient[self.NULL] = False
        Q = P[np.ix_(transient, transient)]
        R = P[transient, self.CONV]
        absorbed = np.linalg.solve(np.eye(Q.shape[0]) - Q, R)
        return float(absorbed[np.flatnonzero(transient) == self.START][0])

    def removal_effects(self, weights=None):
        """Return (removal effect per channel, baseline P(conversion))."""
        counts = self.transition_counts(weights)
        baseline = self._p_conversion(counts)
        effects = np.array([
            max(baseline - self._p_conversion(counts, k), 0.0) / baseline
            for k in range(self.n)])
        return effects, baseline

    def attribution(self, total_conversions, weights=None):
        """Normalise removal effects onto a conversion total."""
        effects, baseline = self.removal_effects(weights)
        total_effect = effects.sum()
        credit = (effects / total_effect * total_conversions
                  if total_effect > 0 else effects)
        return credit, effects, baseline

    def state_names(self, channels):
        return ([">".join(channels[i] for i in h) for h in self.hist]
                + ["(start)", "(conversion)", "(null)"])

    def transition_matrix(self):
        S = self.n_states
        M = self.counts.reshape(S, S)
        row = M.sum(1)
        row[row == 0] = 1.0
        return M / row[:, None]
