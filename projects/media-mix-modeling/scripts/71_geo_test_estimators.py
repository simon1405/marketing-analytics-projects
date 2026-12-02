"""
Can a better estimator, or a different design, rescue the power?

Three questions:
  1. Does a tighter estimator than the plain per-capita DiD reduce the MDE?
  2. If a single-channel test cannot be powered, can a total-paid-media test?
  3. How many geos would a single-channel test actually need?
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
RNG = np.random.default_rng(20261202)
Z = 1.959963985 + 0.841621234
PRE_WKS, N_PERM = 8, 4000

df = pd.read_csv(ROOT / "data" / "geo_media.csv")
df["time"] = pd.to_datetime(df["time"])
geos = sorted(df["geo"].unique())
pop = df.groupby("geo")["population"].first()
panel = df.pivot_table(index="time", columns="geo", values="conversions").sort_index()
percap = panel / pop
n_times = len(panel)

design = json.loads((OUT / "geo_test_design.json").read_text())
PAIRS = [(p["a"], p["b"]) for p in design["pairs"]]


def draw_matched(rng, pairs=None):
    pairs = pairs or PAIRS
    t = [a if rng.random() < 0.5 else b for a, b in pairs]
    c = [b if x == a else a for (a, b), x in zip(pairs, t)]
    return t, c


# ------------------------------------------------------------- estimators
def est_percap_did(t, c, pre, test):
    tp = percap.iloc[pre][t].mean(axis=1).mean()
    tt = percap.iloc[test][t].mean(axis=1).mean()
    cp = percap.iloc[pre][c].mean(axis=1).mean()
    ct = percap.iloc[test][c].mean(axis=1).mean()
    return 100 * ((tt - tp) - (ct - cp)) / (tp + (ct - cp))


def est_pop_weighted_ratio(t, c, pre, test):
    """Group totals, then a ratio-of-ratios. Big geos carry their real weight."""
    tp = panel.iloc[pre][t].to_numpy().sum()
    tt = panel.iloc[test][t].to_numpy().sum()
    cp = panel.iloc[pre][c].to_numpy().sum()
    ct = panel.iloc[test][c].to_numpy().sum()
    return 100 * ((tt / ct) / (tp / cp) - 1)


def est_scaled_control(t, c, pre, test):
    """Counterfactual = control test total scaled by the pre-period T/C ratio."""
    tp = panel.iloc[pre][t].to_numpy().sum()
    tt = panel.iloc[test][t].to_numpy().sum()
    cp = panel.iloc[pre][c].to_numpy().sum()
    ct = panel.iloc[test][c].to_numpy().sum()
    cf = ct * (tp / cp)
    return 100 * (tt - cf) / cf


def est_paired_ratio(t, c, pre, test):
    """Within-pair ratios, averaged. Uses the matching directly."""
    vals = []
    for gt, gc in zip(t, c):
        tp = panel.iloc[pre][gt].sum()
        tt = panel.iloc[test][gt].sum()
        cp = panel.iloc[pre][gc].sum()
        ct = panel.iloc[test][gc].sum()
        if cp > 0 and ct > 0 and tp > 0:
            vals.append((tt / ct) / (tp / cp) - 1)
    return 100 * float(np.mean(vals))


ESTIMATORS = {
    "per-capita DiD": est_percap_did,
    "pop-weighted ratio": est_pop_weighted_ratio,
    "scaled control": est_scaled_control,
    "within-pair ratio": est_paired_ratio,
}


def mde_for(estimator, test_wks, pairs=None, n_perm=N_PERM):
    wins = [(list(range(s - PRE_WKS, s)), list(range(s, s + test_wks)))
            for s in range(PRE_WKS, n_times - test_wks)]
    null = np.empty(n_perm)
    for i in range(n_perm):
        t, c = draw_matched(RNG, pairs)
        pre, test = wins[RNG.integers(len(wins))]
        null[i] = estimator(t, c, pre, test)
    return float(Z * null.std(ddof=1)), float(null.mean())


print("=== estimator comparison, 8-week test, matched pairs ===")
best_name, best_mde = None, 1e9
for name, fn in ESTIMATORS.items():
    mde, bias = mde_for(fn, 8)
    flag = ""
    if mde < best_mde:
        best_mde, best_name = mde, name
        flag = "  <-- tightest"
    print(f"  {name:22s} MDE {mde:6.2f}%   null mean {bias:+.3f}%{flag}")
print(f"\n-> using '{best_name}' (MDE {best_mde:.2f}%)")
BEST = ESTIMATORS[best_name]

print("\n=== MDE by test length, best estimator ===")
by_len = {}
for w in [4, 6, 8, 10, 12, 16, 20, 26]:
    if n_times - w <= PRE_WKS:
        continue
    m, _ = mde_for(BEST, w)
    by_len[w] = m
    print(f"  {w:2d} weeks: {m:6.2f}%")

# --------------------------------------------------- what can we detect?
d = json.loads((OUT / "deck_data_aks.json").read_text())["ytd"]
CH = ["Channel0", "Channel1", "Channel2", "Channel3"]

print("\n=== scenarios: effect size vs MDE ===")
scenarios = [("All paid dark", d["All Channels"]["contrib_pct"], 1.0),
             ("All paid -50%", d["All Channels"]["contrib_pct"], 0.5)]
for c in CH:
    scenarios.append((f"{c} dark", d[c]["contrib_pct"], 1.0))

rows = []
for name, base, frac in scenarios:
    eff = base * frac
    ok = {w: eff >= m for w, m in by_len.items()}
    need = min([w for w, good in sorted(ok.items()) if good], default=None)
    rows.append({"scenario": name, "effect_pct": eff,
                 "min_weeks": need, "mde_8wk": by_len[8],
                 "ratio_8wk": eff / by_len[8]})
    n = f"{need} weeks" if need else "not within 26 weeks"
    print(f"  {name:18s} effect {eff:5.2f}%  ratio@8wk {eff/by_len[8]:4.2f}  -> needs {n}")

# ------------------------------------------- how many geos would we need?
print("\n=== geos required for a single-channel test (8 weeks) ===")
print("   MDE scales ~ 1/sqrt(n_pairs); verified below by resampling pairs with replacement.")
for npairs in [10, 20, 30, 40, 60]:
    if npairs <= len(PAIRS):
        pairs = PAIRS[:npairs]
    else:  # bootstrap extra pairs to emulate a larger panel
        idx = RNG.integers(0, len(PAIRS), npairs)
        pairs = [PAIRS[i] for i in idx]
    m, _ = mde_for(BEST, 8, pairs, n_perm=1500)
    print(f"  {npairs*2:3d} geos ({npairs} pairs): MDE {m:6.2f}%")

print("\n   analytic extrapolation from the 20-geo result:")
for c in CH + ["All Channels"]:
    eff = d[c]["contrib_pct"]
    need_pairs = 10 * (by_len[8] / eff) ** 2
    print(f"     {c:14s} effect {eff:5.2f}%  ->  ~{int(np.ceil(need_pairs))*2:4d} geos at 8 weeks")

out = {"estimators": {k: mde_for(v, 8)[0] for k, v in ESTIMATORS.items()},
       "best_estimator": best_name,
       "mde_by_length_pct": by_len,
       "scenarios": rows}
(OUT / "geo_test_power.json").write_text(json.dumps(out, indent=2))
print("\nwrote geo_test_power.json")
