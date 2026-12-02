"""Out-of-time holdout validation: train/test accuracy and whether the
business conclusions survive dropping the last 13 weeks from training."""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
TAB = OUT / "tables_holdout"
TAB.mkdir(parents=True, exist_ok=True)
CH = ["Channel0", "Channel1", "Channel2", "Channel3"]
YTD = ("2023-01-02", "2023-09-25")

from meridian.model import model
from meridian.analysis import analyzer

mmm = model.load_mmm(str(OUT / "meridian_holdout.pkl"))
az_ = analyzer.Analyzer(mmm)
times = [str(t)[:10] for t in mmm.input_data.time.values]

res = {}

# ---------------- convergence ----------------
rh = pd.DataFrame(az_.rhat_summary())
rh.to_csv(TAB / "rhat_summary.csv")
res["max_rhat"] = float(rh["max_r_hat"].max())
print("max r_hat:", round(res["max_rhat"], 4))

# ---------------- train vs test ----------------
pa = az_.predictive_accuracy()
df = pa.to_dataframe().reset_index()
df.to_csv(TAB / "predictive_accuracy.csv", index=False)
print("\n=== predictive accuracy ===")
print(df.to_string(index=False))

piv = df.pivot_table(index=["metric", "geo_granularity"],
                     columns="evaluation_set", values="value")
print("\n=== train vs test ===")
print(piv.round(4).to_string())
res["accuracy"] = {
    f"{m}_{g}_{e}": float(v)
    for (m, g), row in piv.iterrows() for e, v in row.items() if pd.notna(v)
}

# ---------------- did the conclusions move? ----------------
sel = [t for t in times if YTD[0] <= t <= YTD[1]]
sm = az_.summary_metrics(use_kpi=True, include_prior=False,
                         selected_times=sel, confidence_level=0.9)
s = sm.to_dataframe().reset_index()
s.to_csv(TAB / "summary_ytd.csv", index=False)
post = s[s["distribution"] == "posterior"]

res["ytd"] = {}
print("\n=== YTD metrics, holdout-trained model ===")
print(f"{'channel':14s} {'contrib%':>9s} {'CPIK/1k':>9s} {'mROI':>8s}")
for ch, g in post.groupby("channel"):
    g = g.set_index("metric")
    rec = {
        "contrib_pct": float(g.loc["mean", "pct_of_contribution"]),
        "cpik_per_1k": float(g.loc["mean", "cpik"]) * 1000,
        "mroi": float(g.loc["mean", "mroi"]) if pd.notna(g.loc["mean", "mroi"]) else None,
    }
    res["ytd"][str(ch)] = rec
    m = f"{rec['mroi']:.1f}" if rec["mroi"] is not None else "n/a"
    print(f"{str(ch):14s} {rec['contrib_pct']:8.2f}% {rec['cpik_per_1k']:9.2f} {m:>8s}")

# ---------------- side by side with the full-sample model ----------------
full = json.loads((OUT / "deck_data_aks.json").read_text())["ytd"]
print("\n=== CPIK: trained on all 156 wks  vs  trained on first 143 wks ===")
print(f"{'channel':14s} {'full':>9s} {'holdout':>9s} {'delta':>9s}")
res["comparison"] = {}
for c in CH + ["All Channels"]:
    a = full[c]["cpik_per_1k"]
    b = res["ytd"][c]["cpik_per_1k"]
    res["comparison"][c] = {"full": a, "holdout": b, "pct_change": 100 * (b / a - 1)}
    print(f"{c:14s} {a:9.2f} {b:9.2f} {100*(b/a-1):+8.1f}%")

rank_full = sorted(CH, key=lambda c: full[c]["cpik_per_1k"])
rank_hold = sorted(CH, key=lambda c: res["ytd"][c]["cpik_per_1k"])
res["rank_full"], res["rank_holdout"] = rank_full, rank_hold
print("\nrank full   :", " < ".join(rank_full))
print("rank holdout:", " < ".join(rank_hold))
print("ranking identical:", rank_full == rank_hold)

# ---------------- weekly fit in the held-out window ----------------
eva = az_.expected_vs_actual_data().to_dataframe().reset_index()
nat = (eva[eva["metric"] == "mean"]
       .groupby("time")[["expected", "actual"]].sum().reset_index())
nat["time"] = nat["time"].astype(str).str[:10]
nat["in_holdout"] = nat["time"] >= "2023-10-23"
nat["err_pct"] = 100 * (nat["expected"] - nat["actual"]) / nat["actual"]
nat.to_csv(TAB / "fit_national_weekly.csv", index=False)
test = nat[nat["in_holdout"]]
print(f"\n=== held-out weeks ({len(test)}) ===")
print(test[["time", "actual", "expected", "err_pct"]].to_string(index=False))
res["holdout_weeks"] = {
    "n": int(len(test)),
    "mean_signed_err_pct": float(test["err_pct"].mean()),
    "mean_abs_err_pct": float(test["err_pct"].abs().mean()),
    "total_actual": float(test["actual"].sum()),
    "total_expected": float(test["expected"].sum()),
}
res["holdout_weeks"]["total_err_pct"] = 100 * (
    res["holdout_weeks"]["total_expected"] / res["holdout_weeks"]["total_actual"] - 1)
print("\nsummary:", json.dumps(res["holdout_weeks"], indent=2))

(OUT / "results_holdout.json").write_text(json.dumps(res, indent=2, default=float))
print("\nwrote results_holdout.json")
