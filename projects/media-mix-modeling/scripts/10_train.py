"""
Fit a Google Meridian geo-level MMM on the public simulated geo_media sample.

Design mirrors a typical commercial geo MMM:
  * geo x week panel, paid media given as impressions + spend
  * non-revenue KPI (conversions)  -> results reported as CPIK, not ROI
  * two continuous controls
  * population-scaled geo hierarchy

Because the KPI is non-revenue and no revenue-per-KPI is supplied, Meridian's
default currency-denominated ROI prior is meaningless. We set the ROI prior
explicitly using Meridian's documented "total paid media contribution" prior:
an assumption that paid media drives p_mean of total KPI, with uncertainty p_sd.

Usage:
  python 10_train.py --mode smoke
  python 10_train.py --mode full
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "geo_media.csv"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

CHANNELS = ["Channel0", "Channel1", "Channel2", "Channel3"]
CONTROLS = ["competitor_activity_score_control", "sentiment_score_control"]

# --- Prior assumption, stated up front -------------------------------------
# Expected share of total conversions driven by the four paid channels combined,
# and its prior standard deviation. These are Meridian's own documented defaults
# for a non-revenue KPI with no revenue-per-KPI; we set them explicitly so the
# assumption is on the record rather than implicit.
P_MEAN = 0.40
P_SD = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--knots", type=int, default=None,
                    help="Number of baseline knots. None = Meridian default (one per week).")
    ap.add_argument("--tag", default=None, help="Output suffix; defaults to --mode.")
    ap.add_argument("--adapt", type=int, default=None)
    ap.add_argument("--burnin", type=int, default=None)
    ap.add_argument("--keep", type=int, default=None)
    ap.add_argument("--chains", type=int, default=None)
    ap.add_argument("--aks", action="store_true",
                    help="Use Meridian's automatic knot selection instead of a fixed count.")
    ap.add_argument("--holdout-start", default=None,
                    help="First date of an out-of-time holdout window, e.g. 2023-10-23.")
    ap.add_argument("--holdout-end", default=None,
                    help="Last date of the holdout window (inclusive).")
    args = ap.parse_args()

    if args.mode == "smoke":
        n_chains, n_adapt, n_burnin, n_keep, n_prior = 2, 50, 50, 50, 100
    else:
        # 4 chains x 1000 kept draws = 4000 posterior draws, sized for an
        # 8-core CPU-only machine (JAX vmaps the chains).
        n_chains, n_adapt, n_burnin, n_keep, n_prior = 4, 500, 500, 1000, 500

    n_chains = args.chains or n_chains
    n_adapt = args.adapt or n_adapt
    n_burnin = args.burnin or n_burnin
    n_keep = args.keep or n_keep

    from meridian import constants as c
    from meridian.data import load
    from meridian.model import model, spec, prior_distribution
    from meridian.backend import config as backend_config
    import meridian.backend as backend

    print("backend:", backend_config.get_backend(), "float:", backend.np_float_dtype)

    # ---------------- load ----------------
    coord_to_columns = load.CoordToColumns(
        time="time",
        geo="geo",
        controls=CONTROLS,
        population="population",
        kpi="conversions",
        media=[f"{ch}_impression" for ch in CHANNELS],
        media_spend=[f"{ch}_spend" for ch in CHANNELS],
    )
    loader = load.CsvDataLoader(
        csv_path=str(DATA),
        kpi_type="non_revenue",
        coord_to_columns=coord_to_columns,
        media_to_channel={f"{ch}_impression": ch for ch in CHANNELS},
        media_spend_to_channel={f"{ch}_spend": ch for ch in CHANNELS},
    )
    data = loader.load()
    print("kpi:", data.kpi.shape, "media:", data.media.shape, "controls:", data.controls.shape)

    # ---------------- ROI prior from total paid media contribution ----------
    df = pd.read_csv(DATA)
    spend_per_channel = df[[f"{ch}_spend" for ch in CHANNELS]].sum().to_numpy()
    total_kpi = float(df["conversions"].sum())

    roi_mean = P_MEAN * total_kpi / spend_per_channel.sum()
    roi_sd = P_SD * total_kpi / np.sqrt((spend_per_channel**2).sum())
    sigma = np.sqrt(np.log((roi_sd / roi_mean) ** 2 + 1))
    mu = np.log(roi_mean) - 0.5 * sigma**2
    mu = np.asarray(mu, dtype=backend.np_float_dtype)
    sigma = np.asarray(sigma, dtype=backend.np_float_dtype)
    print(
        f"ROI prior (conversions per $): mean={roi_mean:,.2f} sd={roi_sd:,.2f} "
        f"-> LogNormal(mu={float(mu):.4f}, sigma={float(sigma):.4f})"
    )

    prior = prior_distribution.PriorDistribution(
        roi_m=backend.tfd.LogNormal(mu, sigma, name=c.ROI_M)
    )

    holdout = None
    if args.holdout_start or args.holdout_end:
        holdout = spec.HoldoutSpec(
            spec=[spec.DateRange(start_date=args.holdout_start,
                                 end_date=args.holdout_end)]
        )
        print(f"holdout window: {args.holdout_start} .. {args.holdout_end}")

    model_spec = spec.ModelSpec(
        prior=prior,
        holdout=holdout,
        media_effects_dist="log_normal",
        hill_before_adstock=False,
        max_lag=8,
        unique_sigma_for_each_geo=False,
        paid_media_prior_type="roi",
        knots=args.knots,
        enable_aks=args.aks,
    )

    mmm = model.Meridian(input_data=data, model_spec=model_spec)

    t0 = time.time()
    print(f"sampling prior ({n_prior})...", flush=True)
    mmm.sample_prior(n_prior)
    print(
        f"sampling posterior (chains={n_chains} adapt={n_adapt} "
        f"burnin={n_burnin} keep={n_keep})...",
        flush=True,
    )
    mmm.sample_posterior(
        n_chains=n_chains,
        n_adapt=n_adapt,
        n_burnin=n_burnin,
        n_keep=n_keep,
        seed=20260101,
    )
    elapsed = time.time() - t0
    print(f"sampling done in {elapsed/60:.1f} min", flush=True)

    suffix = args.tag or args.mode
    path = OUT / f"meridian_{suffix}.pkl"
    model.save_mmm(mmm, str(path))
    print("saved:", path)

    meta = {
        "mode": args.mode,
        "tag": suffix,
        "knots": args.knots,
        "enable_aks": args.aks,
        "holdout_start": args.holdout_start,
        "holdout_end": args.holdout_end,
        "n_chains": n_chains,
        "n_adapt": n_adapt,
        "n_burnin": n_burnin,
        "n_keep": n_keep,
        "elapsed_min": round(elapsed / 60, 2),
        "p_mean": P_MEAN,
        "p_sd": P_SD,
        "roi_prior_mean_kpi_per_dollar": float(roi_mean),
        "roi_prior_sd_kpi_per_dollar": float(roi_sd),
        "roi_prior_mu": float(mu),
        "roi_prior_sigma": float(sigma),
        "channels": CHANNELS,
        "controls": CONTROLS,
        "n_geos": int(df["geo"].nunique()),
        "n_weeks": int(df["time"].nunique()),
        "total_spend": float(spend_per_channel.sum()),
        "total_kpi": total_kpi,
    }
    (OUT / f"run_meta_{suffix}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
