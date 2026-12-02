"""Compare the baseline-knot specifications side by side."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

SPECS = [
    ("knots156", "results_knots156.json", "156 knots (1/week, Meridian default)"),
    ("final", "results_final.json", "26 knots (1 / 6 weeks)"),
    ("aks", "results_aks.json", "Automatic knot selection"),
]
CH = ["Channel0", "Channel1", "Channel2", "Channel3"]

rows = []
for tag, fn, label in SPECS:
    p = OUT / fn
    if not p.exists():
        print(f"[skip] {fn} not found")
        continue
    r = json.loads(p.read_text())
    ytd = r["summary_ytd"]
    pa = {f"{d['metric']}_{d['geo_granularity']}": d["value"] for d in r["predictive_accuracy"]}
    rows.append({
        "tag": tag,
        "label": label,
        "max_rhat": r["rhat"]["max_r_hat_overall"],
        "r2_nat": pa.get("R_Squared_national"),
        "r2_geo": pa.get("R_Squared_geo"),
        "mape_geo": pa.get("MAPE_geo"),
        "paid_contrib": ytd["All Channels"]["pct_of_contribution"],
        "cpik_all": ytd["All Channels"]["cpik"] * 1000,
        **{f"cpik_{c}": ytd[c]["cpik"] * 1000 for c in CH},
        **{f"contrib_{c}": ytd[c]["pct_of_contribution"] for c in CH},
        **{f"mroi_{c}": ytd[c].get("mroi") for c in CH},
    })

print(f"{'spec':40s} {'maxRhat':>8s} {'R2 nat':>8s} {'R2 geo':>8s} {'paid %':>8s} {'CPIK/1k':>9s}")
print("-" * 86)
for r in rows:
    print(f"{r['label']:40s} {r['max_rhat']:8.3f} {r['r2_nat']:8.3f} {r['r2_geo']:8.3f} "
          f"{r['paid_contrib']:7.1f}% {r['cpik_all']:9.2f}")

print("\nPer-channel CPIK ($ per 1,000 incremental conversions), YTD")
print(f"{'spec':40s} " + " ".join(f"{c:>10s}" for c in CH))
print("-" * 86)
for r in rows:
    print(f"{r['label']:40s} " + " ".join(f"{r['cpik_'+c]:10.2f}" for c in CH))

print("\nRank by CPIK (best first) — is the ordering stable?")
for r in rows:
    order = sorted(CH, key=lambda c: r["cpik_" + c])
    print(f"  {r['label']:40s} {' < '.join(order)}")

(OUT / "spec_comparison.json").write_text(json.dumps(rows, indent=2))
print("\nwrote spec_comparison.json")
