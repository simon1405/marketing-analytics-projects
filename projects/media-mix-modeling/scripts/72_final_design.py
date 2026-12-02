"""
Final geo lift test design: the recommended assignment, timing, cost, the
precision it buys, and how the result feeds back into Meridian's prior.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
RNG = np.random.default_rng(20261203)
Z90 = 1.6448536

df = pd.read_csv(ROOT / "data" / "geo_media.csv")
df["time"] = pd.to_datetime(df["time"])
SPEND = [c for c in df.columns if c.endswith("_spend")]
pop = df.groupby("geo")["population"].first()

design = json.loads((OUT / "geo_test_design.json").read_text())
power = json.loads((OUT / "geo_test_power.json").read_text())
aks = json.loads((OUT / "deck_data_aks.json").read_text())["ytd"]
PAIRS = [(p["a"], p["b"]) for p in design["pairs"]]
by_len = {int(k): v for k, v in power["mde_by_length_pct"].items()}

# ---- fix the assignment once, balancing treatment-group population near 50%
best = None
for _ in range(6000):
    t = [a if RNG.random() < 0.5 else b for a, b in PAIRS]
    share = pop[t].sum() / pop.sum()
    if best is None or abs(share - 0.5) < abs(best[1] - 0.5):
        best = (list(t), share)
TREAT, share = best
CTRL = [b if a in TREAT else a for a, b in PAIRS]
print(f"treatment geos ({len(TREAT)}): {', '.join(sorted(TREAT))}")
print(f"control   geos ({len(CTRL)}): {', '.join(sorted(CTRL))}")
print(f"treatment share of population: {share:.1%}")

g = df.groupby("geo")
conv_share = g["conversions"].sum()[TREAT].sum() / df["conversions"].sum()
spend_share = df.groupby("geo")[SPEND].sum().sum(axis=1)[TREAT].sum() / df[SPEND].to_numpy().sum()
print(f"treatment share of conversions: {conv_share:.1%}")
print(f"treatment share of paid spend:  {spend_share:.1%}")

# ---- balance check on the pre-period
panel = df.pivot_table(index="time", columns="geo", values="conversions").sort_index()
percap = panel / pop
pre = percap.iloc[-16:-8]
tt, cc = pre[TREAT].mean(axis=1), pre[CTRL].mean(axis=1)
print(f"\npre-period balance (last 8 weeks before the final 8):")
print(f"  mean per-capita conversions  T {tt.mean():.2f}  C {cc.mean():.2f}  "
      f"gap {100*(tt.mean()/cc.mean()-1):+.2f}%")
print(f"  weekly correlation T vs C: {np.corrcoef(tt, cc)[0,1]:.3f}")

# ---- timing, allowing for carryover contamination at the start
# Weekly retention r per channel (effect remaining after one week), weighted by
# each channel's share of PAID contribution: this is the fraction of the
# pre-test media effect still active k weeks into the dark period.
RETENTION = {"Channel0": 0.491, "Channel1": 0.548, "Channel2": 0.139, "Channel3": 0.825}
CH = list(RETENTION)
paid_total = sum(aks[c]["contrib_pct"] for c in CH)
w = {c: aks[c]["contrib_pct"] / paid_total for c in CH}


def residual(k):
    """Share of the pre-test media effect still live in week k of the dark period."""
    return sum(w[c] * RETENTION[c] ** k for c in CH)


print("\ncarryover contamination during the dark period "
      "(share of pre-test media effect still live):")
for k in range(1, 9):
    print(f"  week {k}: {residual(k):5.1%}")
burn_in = next(k for k in range(1, 13) if residual(k) < 0.25)
print(f"-> discard the first {burn_in} weeks (contamination falls below 25%)")

effect_raw = aks["All Channels"]["contrib_pct"]
lengths = sorted(by_len)
vals = [by_len[k] for k in lengths]

print(f"\ndark-period options (measurement starts week {burn_in+1}):")
options = []
for dark in [8, 10, 12, 16]:
    meas = dark - burn_in
    mde_d = float(np.interp(meas, lengths, vals))
    atten = float(np.mean([residual(k) for k in range(burn_in + 1, dark + 1)]))
    eff_d = effect_raw * (1 - atten)
    cost_conv = aks["All Channels"]["incremental"] / 39 * conv_share * dark
    cost_spend = df[df.geo.isin(TREAT)].groupby("time")[SPEND].sum().sum(axis=1).mean() * dark
    options.append({"dark_weeks": dark, "measure_weeks": meas, "mde_pct": mde_d,
                    "attenuation": atten, "effect_pct": eff_d,
                    "power_ratio": eff_d / mde_d, "cost_spend": cost_spend,
                    "cost_conversions": cost_conv})
    print(f"  {dark:2d} wk dark -> {meas:2d} wk measured · MDE {mde_d:5.2f}% · "
          f"effect {eff_d:5.2f}% (attenuated {atten:4.1%}) · ratio {eff_d/mde_d:4.2f} · "
          f"cost ${cost_spend/1e6:4.2f}M / {cost_conv/1e6:5.0f}M conv")

REC = next(o for o in options if o["power_ratio"] >= 1.45)
DARK, MEASURE = REC["dark_weeks"], REC["measure_weeks"]
mde, effect = REC["mde_pct"], REC["effect_pct"]
print(f"\n-> recommend {DARK} weeks dark, measuring weeks {burn_in+1}-{DARK} "
      f"(ratio {REC['power_ratio']:.2f})")

# ---- cost
wk_spend_treat = df[df.geo.isin(TREAT)].groupby("time")[SPEND].sum().sum(axis=1).mean()
wk_conv_treat_incr = aks["All Channels"]["incremental"] / 39 * conv_share
print(f"\ncost of {DARK} weeks fully dark in the treatment geos:")
print(f"  media spend not spent:   ${wk_spend_treat*DARK:,.0f}")
print(f"  incremental conversions forgone: {wk_conv_treat_incr*DARK:,.0f}")
print(f"  as a share of a full year's conversions: "
      f"{100*wk_conv_treat_incr*DARK/(df['conversions'].sum()/156*52):.2f}%")

# ---- precision bought, and the prior it replaces
sd_pct = mde / (1.959963985 + 0.841621234)
ci90 = Z90 * sd_pct
print(f"\nprecision of the measurement:")
print(f"  SD of the lift estimate {sd_pct:.2f}pp  ->  90% CI about +/-{ci90:.2f}pp")
print(f"  measured contribution would read {effect:.1f}% +/- {ci90:.1f}pp")

print(f"\nprior it replaces:")
print(f"  today       p_mean 0.40  p_sd 0.20   (assumption)")
print(f"  after test  p_mean {effect/100:.2f}  p_sd {sd_pct/100:.3f}   (measured)")
print(f"  prior SD shrinks {0.20/(sd_pct/100):.1f}x")
print(f"\n  model posterior today: {aks['All Channels']['contrib_lo']:.1f}-"
      f"{aks['All Channels']['contrib_hi']:.1f}% (90%), but that interval still "
      f"carries the prior.")

res = {
    "treatment_geos": sorted(TREAT), "control_geos": sorted(CTRL),
    "treatment_pop_share": float(share), "treatment_conv_share": float(conv_share),
    "treatment_spend_share": float(spend_share),
    "pre_period_gap_pct": float(100 * (tt.mean() / cc.mean() - 1)),
    "pre_period_corr": float(np.corrcoef(tt, cc)[0, 1]),
    "options": options,
    "dark_weeks": DARK, "burn_in_weeks": burn_in, "measurement_weeks": MEASURE,
    "mde_pct": float(mde), "expected_effect_pct": float(effect),
    "power_ratio": float(effect / mde),
    "cost_spend": float(wk_spend_treat * DARK),
    "cost_conversions": float(wk_conv_treat_incr * DARK),
    "lift_sd_pp": float(sd_pct), "lift_ci90_pp": float(ci90),
    "new_p_mean": float(effect / 100), "new_p_sd": float(sd_pct / 100),
    "prior_sd_shrink": float(0.20 / (sd_pct / 100)),
    "single_channel_geos_needed": {
        c: int(np.ceil(10 * (by_len[8] / aks[c]["contrib_pct"]) ** 2) * 2)
        for c in ["Channel0", "Channel1", "Channel2", "Channel3"]},
}
(OUT / "geo_test_final.json").write_text(json.dumps(res, indent=2))
print("\nwrote geo_test_final.json")
