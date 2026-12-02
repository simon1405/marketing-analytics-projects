"""
Geo lift test design: matched-pair assignment + empirical power analysis.

The minimum detectable effect is derived by permutation, not from a formula:
we take real historical windows where no treatment happened, randomly assign
geos to treatment and control many times, run the same difference-in-differences
estimator we would run for real, and read the spread of the resulting null
distribution. That spread carries the panel's actual geo-level noise and
cross-geo correlation, which a closed-form power calculation would not.

MDE = (z_{1-a/2} + z_{1-b}) * SD(null)  = 2.802 * SD(null) at 80% power, 5% two-sided.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
RNG = np.random.default_rng(20261201)
Z = 1.959963985 + 0.841621234  # 80% power, 5% two-sided

PRE_WKS = 8
TEST_WKS = 8
N_PERM = 4000

df = pd.read_csv(ROOT / "data" / "geo_media.csv")
df["time"] = pd.to_datetime(df["time"])
geos = sorted(df["geo"].unique())
pop = df.groupby("geo")["population"].first()

panel = df.pivot_table(index="time", columns="geo", values="conversions").sort_index()
percap = panel / pop  # conversions per head, so geo size does not dominate
times = list(panel.index)
print(f"panel: {panel.shape[0]} weeks x {panel.shape[1]} geos")


# ---------------------------------------------------------------- assignment
def matched_pairs():
    """Pair geos on population and on pre-period per-capita conversion level."""
    stats = pd.DataFrame({
        "pop": pop,
        "mean": percap.mean(),
        "sd": percap.std(),
    })
    # standardise, then greedily pair nearest neighbours in that space
    z = (stats - stats.mean()) / stats.std()
    remaining = list(z.index)
    pairs = []
    while len(remaining) > 1:
        a = remaining.pop(0)
        d = {b: np.linalg.norm(z.loc[a] - z.loc[b]) for b in remaining}
        b = min(d, key=d.get)
        remaining.remove(b)
        pairs.append((a, b, d[b]))
    return pairs


PAIRS = matched_pairs()
print(f"\n{len(PAIRS)} matched pairs (distance in standardised pop/level/variability space):")
for a, b, d in PAIRS:
    print(f"  {a:7s} <-> {b:7s}  d={d:.3f}   pop {pop[a]:>10,.0f} / {pop[b]:>10,.0f}")


def draw_matched(rng):
    t = [a if rng.random() < 0.5 else b for a, b, _ in PAIRS]
    c = [b if x == a else a for (a, b, _), x in zip(PAIRS, t)]
    return t, c


def draw_random(rng):
    g = list(geos)
    rng.shuffle(g)
    return g[:10], g[10:]


# ---------------------------------------------------------------- estimator
def did_pct(treat, ctrl, pre_idx, test_idx):
    """DiD on per-capita conversions, expressed as % of the treatment group's
    counterfactual conversions over the test window."""
    tp = percap.iloc[pre_idx][treat].mean(axis=1).mean()
    tt = percap.iloc[test_idx][treat].mean(axis=1).mean()
    cp = percap.iloc[pre_idx][ctrl].mean(axis=1).mean()
    ct = percap.iloc[test_idx][ctrl].mean(axis=1).mean()
    effect = (tt - tp) - (ct - cp)
    counterfactual = tp + (ct - cp)
    return 100 * effect / counterfactual


# windows with no treatment -> the null
starts = range(PRE_WKS, len(times) - TEST_WKS)
windows = [(list(range(s - PRE_WKS, s)), list(range(s, s + TEST_WKS))) for s in starts]
print(f"\n{len(windows)} placebo windows x {N_PERM} assignments")

results = {}
for label, draw in [("matched pairs", draw_matched), ("simple random", draw_random)]:
    null = []
    for _ in range(N_PERM):
        t, c = draw(RNG)
        pre_idx, test_idx = windows[RNG.integers(len(windows))]
        null.append(did_pct(t, c, pre_idx, test_idx))
    null = np.array(null)
    sd = null.std(ddof=1)
    results[label] = {
        "null_mean_pct": float(null.mean()),
        "null_sd_pct": float(sd),
        "mde_pct": float(Z * sd),
        "p05": float(np.percentile(null, 5)),
        "p95": float(np.percentile(null, 95)),
    }
    print(f"\n{label}:")
    print(f"  null mean {null.mean():+.3f}%  sd {sd:.3f}%  "
          f"90% of placebo runs within [{np.percentile(null,5):+.2f}%, {np.percentile(null,95):+.2f}%]")
    print(f"  MDE at 80% power, 5% two-sided: {Z*sd:.2f}% of treatment-group conversions")

best = min(results, key=lambda k: results[k]["mde_pct"])
print(f"\n-> {best} is the tighter design "
      f"({results[best]['mde_pct']:.2f}% vs {results['simple random' if best=='matched pairs' else 'matched pairs']['mde_pct']:.2f}%)")

# ------------------------------------------- MDE as a function of test length
print("\n=== MDE by test length (matched pairs, 8-week pre-period) ===")
by_len = {}
for wks in [4, 6, 8, 10, 12, 16]:
    wins = [(list(range(s - PRE_WKS, s)), list(range(s, s + wks)))
            for s in range(PRE_WKS, len(times) - wks)]
    null = []
    for _ in range(N_PERM):
        t, c = draw_matched(RNG)
        pre_idx, test_idx = wins[RNG.integers(len(wins))]
        null.append(did_pct(t, c, pre_idx, test_idx))
    sd = np.array(null).std(ddof=1)
    by_len[wks] = float(Z * sd)
    print(f"  {wks:2d} weeks: MDE {Z*sd:5.2f}%")

# ---------------------------------------- what effect would each channel give
d = json.loads((OUT / "deck_data_aks.json").read_text())["ytd"]
CH = ["Channel0", "Channel1", "Channel2", "Channel3"]
half_life = {"Channel0": 1.0, "Channel1": 1.2, "Channel2": 0.4, "Channel3": 4.6}

print("\n=== going fully dark in treatment geos: expected effect vs MDE ===")
mde8 = by_len[8]
rows = []
for c in CH:
    eff = d[c]["contrib_pct"]          # % of all conversions this channel drives
    ratio = eff / mde8
    rows.append({"channel": c, "effect_pct": eff, "mde8_pct": mde8,
                 "effect_over_mde": ratio, "half_life_wks": half_life[c],
                 "detectable": ratio >= 1.0})
    print(f"  {c}: dark removes ~{eff:.2f}% of conversions · MDE(8wk) {mde8:.2f}% "
          f"-> effect/MDE {ratio:4.2f}  {'DETECTABLE' if ratio >= 1 else 'under-powered'}")

print("\n=== test length needed for each channel (full dark) ===")
for c in CH:
    eff = d[c]["contrib_pct"]
    need = [w for w, m in sorted(by_len.items()) if eff >= m]
    print(f"  {c}: {'>= ' + str(min(need)) + ' weeks' if need else 'not detectable within 16 weeks'}")

# ---------------------------------------------------------------- cost
print("\n=== cost of a full-dark test (treatment geos, 8 weeks) ===")
wk_spend = {c: d[c]["spend"] / 39 for c in CH}      # YTD spend was 39 weeks
wk_conv = {c: d[c]["incremental"] / 39 for c in CH}
for c in CH:
    print(f"  {c}: 8wk spend saved in half the geos ${wk_spend[c]*8*0.5:>10,.0f} · "
          f"conversions forgone {wk_conv[c]*8*0.5:>14,.0f}")

out = {
    "assignment": results,
    "chosen_assignment": best,
    "mde_by_test_length_pct": by_len,
    "pairs": [{"a": a, "b": b, "distance": float(dd)} for a, b, dd in PAIRS],
    "channel_power": rows,
    "weekly_spend": wk_spend,
    "weekly_incremental": wk_conv,
    "params": {"pre_weeks": PRE_WKS, "n_permutations": N_PERM,
               "power": 0.80, "alpha": 0.05, "z_sum": Z},
}
(OUT / "geo_test_design.json").write_text(json.dumps(out, indent=2))
print("\nwrote geo_test_design.json")
