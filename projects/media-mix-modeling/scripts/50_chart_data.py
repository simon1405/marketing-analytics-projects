"""Condense one model's analysis tables into the exact numbers the deck slides use."""
import json
import sys
from pathlib import Path

import pandas as pd

TAG = sys.argv[1] if len(sys.argv) > 1 else "aks"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
TAB = OUT / f"tables_{TAG}"
CH = ["Channel0", "Channel1", "Channel2", "Channel3"]

res = json.loads((OUT / f"results_{TAG}.json").read_text())
out = {"tag": TAG}

# ---- headline, YTD and prior-year YTD
for win in ["ytd", "pytd", "full"]:
    s = res[f"summary_{win}"]
    out[win] = {
        c: {
            "spend": s[c]["spend"],
            "pct_of_spend": s[c]["pct_of_spend"],
            "incremental": s[c]["incremental_outcome"],
            "incremental_lo": s[c]["incremental_outcome_ci_lo"],
            "incremental_hi": s[c]["incremental_outcome_ci_hi"],
            "contrib_pct": s[c]["pct_of_contribution"],
            "contrib_lo": s[c]["pct_of_contribution_ci_lo"],
            "contrib_hi": s[c]["pct_of_contribution_ci_hi"],
            "cpik_per_1k": s[c]["cpik"] * 1000,
            "cpik_lo_per_1k": s[c]["cpik_ci_lo"] * 1000,
            "cpik_hi_per_1k": s[c]["cpik_ci_hi"] * 1000,
            "mroi": s[c].get("mroi"),
        }
        for c in CH + ["All Channels"]
    }

out["diagnostics"] = {
    "max_rhat": res["rhat"]["max_r_hat_overall"],
    "predictive_accuracy": {f"{d['metric']}_{d['geo_granularity']}": d["value"]
                            for d in res["predictive_accuracy"]},
}

# ---- response curves: incremental outcome vs spend multiplier
rc = pd.read_csv(TAB / "response_curves.csv")
rc = rc[rc["metric"] == "mean"]
out["response_curves"] = {
    c: [{"mult": float(r.spend_multiplier), "spend": float(r.spend),
         "incr": float(r.incremental_outcome)}
        for r in rc[rc["channel"] == c].sort_values("spend_multiplier").itertuples()]
    for c in CH
}

# ---- adstock decay (posterior mean)
ad = pd.read_csv(TAB / "adstock_decay.csv")
ad = ad[ad["distribution"] == "posterior"]
out["adstock"] = {
    c: [{"w": float(r.time_units), "v": float(r.mean)}
        for r in ad[ad["channel"] == c].sort_values("time_units").itertuples()]
    for c in CH
}
out["adstock_halflife"] = {}
for c in CH:
    pts = out["adstock"][c]
    hl = next((p["w"] for p in pts if p["v"] <= 0.5), None)
    out["adstock_halflife"][c] = hl

# ---- optimisation
op = pd.read_csv(TAB / "optimization_ytd.csv")
if "metric" in op.columns:
    op = op[op["metric"] == "mean"]
out["optimization"] = {}
for scen in ["current", "optimized"]:
    d = op[op["scenario"] == scen]
    out["optimization"][scen] = {
        str(r.channel): {"spend": float(r.spend), "incr": float(r.incremental_outcome),
                         "cpik_per_1k": float(r.cpik) * 1000, "mroi": float(r.mroi)}
        for r in d.itertuples() if str(r.channel) in CH
    }
cur = out["optimization"]["current"]
opt = out["optimization"]["optimized"]
out["optimization"]["totals"] = {
    "spend": sum(v["spend"] for v in cur.values()),
    "incr_current": sum(v["incr"] for v in cur.values()),
    "incr_optimized": sum(v["incr"] for v in opt.values()),
}
t = out["optimization"]["totals"]
t["gain"] = t["incr_optimized"] - t["incr_current"]
t["gain_pct"] = 100 * t["gain"] / t["incr_current"]

(OUT / f"deck_data_{TAG}.json").write_text(json.dumps(out, indent=2))
print(f"wrote deck_data_{TAG}.json")

# ---- readable summary
print(f"\n=== {TAG} · YTD (39 weeks, Q1-Q3 2023) ===")
print(f"{'channel':14s} {'spend':>13s} {'spend%':>7s} {'incr conv':>16s} {'contrib%':>9s} "
      f"{'CPIK/1k':>9s} {'CPIK 90% CI':>20s} {'mROI':>8s}")
for c in CH + ["All Channels"]:
    d = out["ytd"][c]
    ci = f"{d['cpik_lo_per_1k']:.2f}-{d['cpik_hi_per_1k']:.2f}"
    m = f"{d['mroi']:.1f}" if pd.notna(d["mroi"]) else "n/a"
    print(f"{c:14s} {d['spend']:13,.0f} {d['pct_of_spend']:6.1f}% {d['incremental']:16,.0f} "
          f"{d['contrib_pct']:8.2f}% {d['cpik_per_1k']:9.2f} {ci:>20s} {m:>8s}")

print(f"\nhalf-life (weeks): {out['adstock_halflife']}")
print(f"\noptimisation: budget ${t['spend']:,.0f} fixed")
for c in CH:
    print(f"  {c}: ${cur[c]['spend']:,.0f} -> ${opt[c]['spend']:,.0f} "
          f"({100*(opt[c]['spend']/cur[c]['spend']-1):+.1f}%)")
print(f"  incremental conversions: {t['incr_current']:,.0f} -> {t['incr_optimized']:,.0f} "
      f"({t['gain_pct']:+.2f}%)")

print(f"\nYTD vs prior-year YTD (paid total):")
for w, lbl in [("pytd", "Q1-Q3 2022"), ("ytd", "Q1-Q3 2023")]:
    d = out[w]["All Channels"]
    print(f"  {lbl}: spend ${d['spend']:,.0f}  contrib {d['contrib_pct']:.1f}%  "
          f"CPIK ${d['cpik_per_1k']:.2f}/1k")
