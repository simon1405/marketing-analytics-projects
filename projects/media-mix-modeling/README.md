# Which media budget change deserves a test?

**Start with Channel 1.** It had the highest modeled spend per 1,000 incremental conversions across all three baseline specifications. On Google Meridian’s **simulated** panel, the selected model projects **1.20% more paid incremental conversions** for the same total budget, primarily by increasing Channel 0 spend and reducing Channel 1 spend. That projection gives a team a hypothesis to validate.

![Channel costs and national holdout performance on the simulated geo panel.](figures/model-evidence.png)

## What the model learned

The analysis covers 20 geographies, 156 weeks, four paid channels and two controls. The KPI is conversions. Reporting covers January 2 through September 25, 2023. A Bayesian geo-level model captures carryover and saturation, with an explicit prior on total paid contribution (mean 40%, standard deviation 20 percentage points).

| Decision check | Result | Implication |
|---|---|---|
| How large is paid contribution? | 26.0% of conversions in the automatic-knot model (90% credible interval 20.4–31.8%). The 26-knot fit estimates 42.4%. | Treat the absolute share as sensitive to the baseline. |
| Which channel looks expensive? | In the selected model, Channel 1 costs $19.84 per 1,000 incremental conversions, compared with $11.04 for Channel 0. Channel 1 ranks last under all three fits. | Prioritize Channel 1 for investigation. The 156-knot model showed poor convergence (max R-hat 1.68). |
| Would a budget shift help? | With channel spend constrained to ±30%, the optimizer projects roughly 25 million additional paid incremental conversions on the simulated $29.7M budget. | Treat the projected gain as a scenario. |
| Does it forecast the next quarter? | Across the final 13 weeks, national predictions exceeded actual total conversions by 16.8%. National weekly MAPE rose from 2.8% in training to 22.4%. | Forecast accuracy is weak. The holdout fit also uses a contribution prior scaled with full-panel totals, which limits the independence of this diagnostic. |

## How to validate paid contribution

The proposed geo experiment pairs 20 markets, then pauses all paid media in one member of each pair for 10 weeks. Measuring weeks 4–10 allows three weeks for media carryover to decay. Simulations put the detectable effect near 16% of treatment-group conversions. The proposed design tests total paid contribution. Individual channel effects are smaller than this design can reliably detect. [Geo design and power estimates](output/geo_test_final.json)

## Inspect or reproduce

[Specification comparison](output/spec_comparison.json) · [Holdout diagnostics](output/results_holdout.json) · [Allocation by channel](output/tables_aks/optimization_ytd.csv) · [Selected model report, HTML](output/meridian_model_results_aks.html)

From this project directory, review the saved fits and regenerate the budget and design summaries with Python, pandas and NumPy:

```bash
python scripts/40_compare.py
python scripts/50_chart_data.py aks
python scripts/72_final_design.py
```

To refit the selected model, use a separate Python 3.12 environment:

```bash
python -m pip install google-meridian==2.2.1
python scripts/10_train.py --mode full --tag aks --aks --chains 4 --adapt 1000 --burnin 1000 --keep 1000
python scripts/20_analyze.py aks
```

The repository includes aggregate results from the supplied fits. Training writes local model files under `output/`. The simulated CSV is distributed with its upstream license. [Google Meridian sample data](https://github.com/google/meridian/blob/4229a279581b11ee09ad6f616324f90778480a25/meridian/data/simulated_data/csv/geo_media.csv) · [Data license](data/LICENSE)
