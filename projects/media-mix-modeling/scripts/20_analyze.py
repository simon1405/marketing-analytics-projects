"""
Extract every number the deck needs from the fitted Meridian model.

Reporting windows
  full : all 156 weeks (2021-01-25 .. 2024-01-15)   - model estimation window
  ytd  : 2023-01-02 .. 2023-09-25 (39 wks, Q1-Q3)   - the "Q3 YTD" read
  pytd : 2022-01-03 .. 2022-09-26 (39 wks, Q1-Q3)   - prior-year comparison

KPI is non-revenue (conversions), so the headline efficiency metric is CPIK
(cost per incremental KPI), not ROI. `roi` here is conversions per dollar.
"""

import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

TAG = sys.argv[1] if len(sys.argv) > 1 else "full"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
TAB = OUT / f"tables_{TAG}"
TAB.mkdir(parents=True, exist_ok=True)

WINDOWS = {
    "ytd": ("2023-01-02", "2023-09-25"),
    "pytd": ("2022-01-03", "2022-09-26"),
}

from meridian.model import model
from meridian.analysis import analyzer, optimizer, summarizer

mmm = model.load_mmm(str(OUT / f"meridian_{TAG}.pkl"))
az_ = analyzer.Analyzer(mmm)
times = [str(np.datetime_as_string(t, unit="D")) if not isinstance(t, str) else str(t)
         for t in mmm.input_data.time.values]
print("times:", len(times), times[0], times[-1])

results = {}


def save(df, name):
    p = TAB / f"{name}.csv"
    df.to_csv(p)
    print("wrote", p.name, df.shape)
    return df


# ---------------------------------------------------------------- diagnostics
rh = az_.rhat_summary()
save(pd.DataFrame(rh), "rhat_summary")
results["rhat"] = {
    "max_r_hat_overall": float(pd.DataFrame(rh)["max_r_hat"].max()),
    "params_over_1p2": int((pd.DataFrame(rh)["max_r_hat"] > 1.2).sum()),
    "n_param_groups": int(len(rh)),
}
print("max r_hat:", results["rhat"]["max_r_hat_overall"])

pa = az_.predictive_accuracy()
pa_df = pa.to_dataframe().reset_index()
save(pa_df, "predictive_accuracy")
results["predictive_accuracy"] = pa_df.to_dict(orient="records")
print(pa_df.to_string())


# ------------------------------------------------------------ summary metrics
def window_times(start, end):
    return [t for t in times if start <= t <= end]


def get_summary(tag, sel=None):
    sm = az_.summary_metrics(use_kpi=True, include_prior=False,
                             selected_times=sel, confidence_level=0.9)
    df = sm.to_dataframe().reset_index()
    save(df, f"summary_{tag}")
    return df


summaries = {"full": get_summary("full", None)}
for tag, (a, b) in WINDOWS.items():
    sel = window_times(a, b)
    print(f"{tag}: {len(sel)} weeks {sel[0]} .. {sel[-1]}")
    summaries[tag] = get_summary(tag, sel)

# baseline (non-paid) contribution
try:
    bs = az_.baseline_summary_metrics(use_kpi=True)
    save(bs.to_dataframe().reset_index(), "baseline_full")
    bsy = az_.baseline_summary_metrics(use_kpi=True,
                                       selected_times=window_times(*WINDOWS["ytd"]))
    save(bsy.to_dataframe().reset_index(), "baseline_ytd")
except Exception:
    traceback.print_exc()


def headline(df, tag):
    """Pull the mean/ci rows into a tidy per-channel record."""
    d = df[df["distribution"] == "posterior"]
    piv = {}
    for ch, g in d.groupby("channel"):
        g = g.set_index("metric")
        rec = {}
        for col in ["impressions", "spend", "pct_of_spend", "cpm",
                    "incremental_outcome", "pct_of_contribution",
                    "roi", "mroi", "cpik", "effectiveness"]:
            if col in g.columns:
                rec[col] = float(g.loc["mean", col]) if "mean" in g.index else None
                if col in ("incremental_outcome", "roi", "cpik", "pct_of_contribution", "mroi"):
                    rec[col + "_ci_lo"] = float(g.loc["ci_lo", col])
                    rec[col + "_ci_hi"] = float(g.loc["ci_hi", col])
        piv[str(ch)] = {k: v if pd.notna(v) else None for k, v in rec.items()}
    results[f"summary_{tag}"] = piv
    return piv


for tag, df in summaries.items():
    headline(df, tag)

print("\n--- YTD headline ---")
for ch, rec in results["summary_ytd"].items():
    print(f"{ch:14s} spend={rec['spend']:>14,.0f} incr={rec['incremental_outcome']:>16,.0f} "
          f"contrib={rec['pct_of_contribution']:6.2f}%  CPIK=${rec['cpik']*1000:7.2f}/1k  "
          f"mROI={rec['mroi'] if rec.get('mroi') is not None else float('nan'):8.2f}")


# ------------------------------------------------------------- curves & decay
save(az_.response_curves(use_kpi=True).to_dataframe().reset_index(), "response_curves")
save(pd.DataFrame(az_.adstock_decay()), "adstock_decay")
save(pd.DataFrame(az_.hill_curves()), "hill_curves")

eva = az_.expected_vs_actual_data()
eva_df = eva.to_dataframe().reset_index()
nat = (eva_df[eva_df["metric"] == "mean"]
       .groupby("time")[["expected", "baseline", "actual"]].sum().reset_index())
save(nat, "fit_national_weekly")
resid = nat["actual"] - nat["expected"]
results["fit"] = {
    "national_r2": float(1 - (resid**2).sum() / ((nat["actual"] - nat["actual"].mean())**2).sum()),
    "national_mape": float((resid.abs() / nat["actual"]).mean()),
}
print("national fit:", results["fit"])


# -------------------------------------------------------------- optimisation
def run_opt(tag, start, end):
    bo = optimizer.BudgetOptimizer(mmm)
    res = bo.optimize(
        use_kpi=True,
        fixed_budget=True,
        start_date=start,
        end_date=end,
        spend_constraint_lower=0.3,
        spend_constraint_upper=0.3,
        confidence_level=0.9,
    )
    rows = []
    for label, ds in [("current", res.nonoptimized_data), ("optimized", res.optimized_data)]:
        df = ds.to_dataframe().reset_index()
        df["scenario"] = label
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    save(out, f"optimization_{tag}")

    try:
        res.output_optimization_summary(f"optimization_{TAG}_{tag}.html", str(OUT))
        print("wrote optimization html for", tag)
    except Exception:
        traceback.print_exc()
    return res, out


opt_res, opt_df = run_opt("ytd", *WINDOWS["ytd"])

# tidy the optimisation comparison for the deck
try:
    d = opt_df[(opt_df.get("metric") == "mean") if "metric" in opt_df.columns else slice(None)]
    piv = {}
    for (scen, ch), g in d.groupby(["scenario", "channel"]):
        piv.setdefault(str(scen), {})[str(ch)] = {
            c: float(g[c].iloc[0]) for c in ["spend", "incremental_outcome", "roi", "cpik", "mroi"]
            if c in g.columns and pd.notna(g[c].iloc[0])
        }
    results["optimization_ytd"] = piv
    print("\n--- optimisation (YTD) ---")
    print(json.dumps(piv, indent=2)[:2000])
except Exception:
    traceback.print_exc()


# --------------------------------------------------------- Meridian's report
try:
    summarizer.Summarizer(mmm).output_model_results_summary(
        f"meridian_model_results_{TAG}.html", str(OUT),
        start_date=WINDOWS["ytd"][0], end_date=WINDOWS["ytd"][1],
    )
    print("wrote meridian_model_results.html")
except Exception:
    traceback.print_exc()

(OUT / f"results_{TAG}.json").write_text(json.dumps(results, indent=2, default=float))
print("\nwrote results.json")
