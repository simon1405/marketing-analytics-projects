# Should the new landing page ship?

**Keep the existing page.** On the public Udacity e-commerce experiment, the new page converted 11.87% of eligible users against 12.02% for the existing page. The estimated change was −0.145 percentage points, or **−1.20% relative**. The 95% interval for relative lift spans **−3.15% to +0.78%** (two-sided p = 0.232).

![Relative conversion lift and its 95% confidence interval against zero.](figures/conversion-lift.png)

## From event log to decision

| Step | What the data shows |
|---|---|
| Audit assignment | 294,478 rows from January 2–24, 2017. For 3,893 rows the assigned group and page served disagree. |
| Establish the denominator | Exclude misrouted rows and every repeated user ID. A further 3,895 aligned rows drop out, leaving **286,690 unique users**. Filtering after assignment can introduce selection bias. |
| Check allocation | With an expected 50/50 split, control has 143,293 users and treatment has 143,397. The cleaned split passes the sample-ratio check (p = 0.846). |
| Estimate the effect | 17,220 control users and 17,025 treatment users converted. Use a pooled two-proportion z-test and a log-rate-ratio interval for relative lift. |
| Decide what to test next | The approximate minimum detectable relative lift was 2.82% at 80% power. Detecting a 1% relative lift at this baseline would require about 1.15 million users per arm. |

The recommendation applies to this cleaned population. A follow-up test should record the assigned variant and delivered page separately and set its sample size against the smallest lift worth shipping.

## Inspect or reproduce

[Dashboard HTML](dashboards/landing-page-readout.html) · [Computed statistics](data/results.json) · [Aggregate data for Power BI](data/arm_counts.csv)

Open the HTML locally for the full readout. To reproduce the statistics, run these commands in this project directory with PowerShell. The fetch script retrieves the pinned public dataset.

```powershell
./analysis/fetch-data.ps1
./analysis/landing-page-test.ps1
```

The [SQL query](sql/arm_counts.sql) independently rebuilds the two arm counts with DuckDB from the same CSV. To explore the measures in Power BI, import `data/arm_counts.csv` as **ArmCounts**, set the count columns to whole numbers, and add each measure in [experiment.dax](powerbi/experiment.dax) separately. Use `arm` on rows for the conversion rate and cards for relative lift and its 95% interval. Format these measures as percentages.

[Public dataset mirror](https://github.com/beery4010/Analyze-AB-Test-Results/blob/c5f321de37402c2425d33c72b840af53e9e6990d/ab_data.csv)
