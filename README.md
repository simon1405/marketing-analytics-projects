# Marketing Analytics Projects

Three marketing decisions at three different scales. The landing-page experiment asks whether to ship a change. The attribution study asks how much credit each channel receives. The media mix model asks which budget change deserves a field test.

| Business question | Finding | Explore |
|---|---|---|
| **Should the new landing page ship?** | Keep the existing page. Across 286,690 eligible users, estimated relative conversion lift was **−1.20%** (95% CI **−3.15% to +0.78%**). | [A/B test and dashboard](projects/landing-page-experiment/) |
| **How much does the reporting model change Instagram’s contribution?** | Of the same 19,613 conversions, last touch credits Instagram with **2,555**, Shapley with **3,044** and Markov with **3,496**. | [Multi-touch attribution](projects/multi-touch-attribution/) |
| **Where should the media team test a budget shift?** | On a simulated geo panel, Channel 1 had the highest estimated cost per 1,000 incremental conversions in all three specifications. A fixed-budget scenario projects **1.20% more paid incremental conversions**. | [Media mix modeling](projects/media-mix-modeling/) |

## A closer look at channel credit

![Percentage change in attributed conversions versus last touch for five channels. Instagram has the largest positive shift under both models.](projects/multi-touch-attribution/figures/channel-credit.png)

Instagram gains credit under both models, while Online Video loses it. A team evaluating either channel on last touch alone would see a materially different picture. Measuring the sales effect of changing spend would require an incrementality test. [Model estimates and bootstrap intervals](projects/multi-touch-attribution/outputs/model_detail.csv)

## Code to explore

- **Experimentation and BI** · Trace one user from exposure to the conversion denominator, then inspect the measures used in the readout. [SQL](projects/landing-page-experiment/sql/arm_counts.sql) · [Power BI measures](projects/landing-page-experiment/powerbi/experiment.dax)
- **Attribution in Python** · Follow journey construction, channel removal and coalition credit through to the model checks. [Model code](projects/multi-touch-attribution/src/mta/) · [Tests](projects/multi-touch-attribution/tests/test_models.py)
- **Bayesian measurement** · Review baseline sensitivity, the 13-week holdout and the design for a matched-geo experiment. [Model comparison](projects/media-mix-modeling/output/spec_comparison.json) · [Geo test design](projects/media-mix-modeling/output/geo_test_final.json)
