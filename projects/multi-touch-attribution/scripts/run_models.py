"""Fit every attribution model and write the result files.

    python -I scripts/run_models.py --data data/raw/campaign_data.csv --out outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mta.data import build_journeys                      # noqa: E402
from mta.heuristics import heuristic_attribution         # noqa: E402
from mta.markov import MarkovChain                       # noqa: E402
from mta.shapley import mask_totals, shapley_values      # noqa: E402

SOURCE_URL = ("https://github.com/MatCyt/Markov-Chain/blob/master/"
              "sample_datasets/campaign_data.csv")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/raw/campaign_data.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--bootstrap", type=int, default=300,
                   help="journey-level bootstrap replicates (0 to skip)")
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--half-life", type=float, default=7.0,
                   help="time-decay half life, in days")
    return p.parse_args(argv)


def journey_diagnostics(D, n):
    L = D["j_len"]
    buckets = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 9), (10, 10 ** 9)]
    by_length = []
    for lo, hi in buckets:
        m = (L >= lo) & (L <= hi)
        label = str(lo) if lo == hi else (f"{lo}+" if hi > 10 ** 8 else f"{lo}-{hi}")
        by_length.append({
            "bucket": label,
            "journeys": int(m.sum()),
            "conversions": int(D["j_conv"][m].sum()),
            "cvr": float(D["j_conv"][m].mean()) if m.sum() else 0.0,
        })

    n_ch = np.array([bin(int(m)).count("1") for m in D["j_mask"]])
    by_channels = [
        {"n_channels": int(k),
         "journeys": int((n_ch == k).sum()),
         "conversions": int(D["j_conv"][n_ch == k].sum()),
         "cvr": float(D["j_conv"][n_ch == k].mean())}
        for k in range(1, n + 1) if (n_ch == k).sum()
    ]
    return by_length, by_channels


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    D = build_journeys(args.data)
    channels, n = D["channels"], len(D["channels"])
    total_conv = float(D["j_conv"].sum())
    total_rev = float(D["j_val"].sum())
    print(f"journeys={D['n_j']}  users={D['n_users']}  "
          f"conversions={total_conv:.0f}  revenue={total_rev:,.0f}")

    models = dict(heuristic_attribution(D, args.half_life))

    mc1 = MarkovChain(D, order=1)
    credit1, effects1, p_conv1 = mc1.attribution(total_conv)
    models["Markov (order 1)"] = credit1

    mc2 = MarkovChain(D, order=2)
    credit2, effects2, p_conv2 = mc2.attribution(total_conv)

    conv_by_mask = mask_totals(D, D["j_conv"].astype(float), n)
    shap_conv = shapley_values(conv_by_mask, n)
    models["Shapley"] = shap_conv
    shap_rev = shapley_values(mask_totals(D, D["j_val"], n), n)

    boot_markov = np.zeros((args.bootstrap, n))
    boot_shapley = np.zeros((args.bootstrap, n))
    uniform = np.full(D["n_j"], 1.0 / D["n_j"])
    for b in range(args.bootstrap):
        w = rng.multinomial(D["n_j"], uniform).astype(float)
        boot_markov[b] = mc1.attribution(float((D["j_conv"] * w).sum()), w)[0]
        boot_shapley[b] = shapley_values(
            mask_totals(D, D["j_conv"].astype(float), n, w), n)
        if (b + 1) % 50 == 0:
            print(f"  bootstrap {b + 1}/{args.bootstrap}")

    def ci(samples):
        if args.bootstrap == 0:
            return np.full((2, n), np.nan)
        return np.percentile(samples, [2.5, 97.5], axis=0)

    ci_markov, ci_shapley = ci(boot_markov), ci(boot_shapley)
    by_length, by_channels = journey_diagnostics(D, n)

    reach = np.array([((D["j_mask"] >> k) & 1).astype(bool).sum()
                      for k in range(n)], float)
    conv_reach = np.array([
        D["j_conv"][((D["j_mask"] >> k) & 1).astype(bool)].sum()
        for k in range(n)], float)
    touches = np.bincount(D["ch"], minlength=n).astype(float)
    states = mc1.state_names(channels)

    results = {
        "meta": {
            "source": "Public multi-touch attribution dataset (650,000 touchpoints)",
            "source_url": SOURCE_URL,
            "rows": int(len(D["df"])),
            "users": D["n_users"],
            "journeys": D["n_j"],
            "conversions": total_conv,
            "revenue": total_rev,
            "overall_cvr": float(D["j_conv"].mean()),
            "date_min": str(D["df"]["time"].min()),
            "date_max": str(D["df"]["time"].max()),
            "n_bootstrap": args.bootstrap,
            "seed": args.seed,
            "half_life_days": args.half_life,
        },
        "channels": channels,
        "touches": touches.tolist(),
        "reach": reach.tolist(),
        "conv_reach": conv_reach.tolist(),
        "models": {k: np.asarray(v).tolist() for k, v in models.items()},
        "markov": {
            "order1": {"attribution": credit1.tolist(),
                       "removal_effect": effects1.tolist(), "p_conv": p_conv1},
            "order2": {"attribution": credit2.tolist(),
                       "removal_effect": effects2.tolist(), "p_conv": p_conv2},
        },
        "shapley": {"conversions": shap_conv.tolist(),
                    "revenue": shap_rev.tolist()},
        "ci": {"markov": ci_markov.tolist(), "shapley": ci_shapley.tolist()},
        "journey_length": by_length,
        "by_n_channels": by_channels,
        "transition_matrix": {"states": states,
                              "matrix": mc1.transition_matrix().tolist()},
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    table = pd.DataFrame(models, index=channels).round(1)
    table.index.name = "channel"
    table.to_csv(args.out / "attribution_by_model.csv")

    pd.DataFrame({
        "channel": channels,
        "touchpoints": touches.astype(int),
        "journeys_reached": reach.astype(int),
        "conversions_in_reach": conv_reach.astype(int),
        "removal_effect_order1": effects1.round(4),
        "removal_effect_order2": effects2.round(4),
        "markov_order1_conversions": credit1.round(1),
        "markov_order2_conversions": credit2.round(1),
        "shapley_conversions": shap_conv.round(1),
        "shapley_revenue": shap_rev.round(2),
        "markov_ci_low": ci_markov[0].round(1),
        "markov_ci_high": ci_markov[1].round(1),
        "shapley_ci_low": ci_shapley[0].round(1),
        "shapley_ci_high": ci_shapley[1].round(1),
    }).to_csv(args.out / "model_detail.csv", index=False)

    pd.DataFrame(mc1.transition_matrix(), index=states, columns=states).round(5) \
        .to_csv(args.out / "markov_transition_matrix.csv")

    print("\n", table.to_string())
    print("\nMarkov order-1 removal effects:",
          dict(zip(channels, effects1.round(3))))
    print("Baseline P(conversion) =", round(p_conv1, 5))
    print("Shapley sum =", round(shap_conv.sum(), 1), "vs total", total_conv)
    print("\nwrote ->", args.out)
    return results


if __name__ == "__main__":
    main()
