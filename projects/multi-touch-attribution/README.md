# How much credit does Instagram receive?

**Instagram’s attributed conversions rise 19% to 37% when the model can credit earlier touches.** Last touch assigns 2,555 conversions to Instagram. Exact Shapley assigns 3,044 and first-order Markov assigns 3,496. Online Video moves in the opposite direction. These shifts show how sensitive a channel scorecard is to its attribution rule.

![Change in conversion credit under Markov and Shapley compared with last touch.](figures/channel-credit.png)

## Where the difference comes from

The July 2018 public log contains **650,000 touches**, **240,108 user IDs** and **19,613 conversions**. Cutting each user’s path at each conversion and retaining the final unconverted path yields 252,464 journeys. The models allocate the same conversion total across five paid channels.

| Method | How it allocates credit | Instagram conversions |
|---|---|---:|
| Last touch | Gives the final channel all the credit | 2,555 |
| Exact Shapley | Shares each converting coalition’s value among its distinct channels | 3,044 (95% bootstrap interval 2,962–3,135) |
| First-order Markov | Redirects transitions into a removed channel to the null state and measures the fall in modeled conversion probability | 3,496 (95% bootstrap interval 3,417–3,589) |

Instagram often appears before another channel. In the fitted chain, after collapsing consecutive same-channel touches, the next state after Instagram is Facebook about 47% of the time. Last touch gives those earlier Instagram appearances no credit on journeys ending elsewhere. [Transition matrix](outputs/markov_transition_matrix.csv)

**Reporting decision.** Show the model-specific estimates alongside last touch. Their spread measures sensitivity to the credit rule. Each model’s interval reflects 300 journey-level bootstrap resamples. Spend and experimental controls are unavailable, so the data support a reporting decision but cannot establish incremental sales or return on spend.

## Inspect or reproduce

[All seven allocation rules](outputs/attribution_by_model.csv) · [Per-channel estimates and intervals](outputs/model_detail.csv) · [Model implementation](src/mta/) · [Data source and schema](data/README.md)

From this project directory, with Python 3.10 or later and an activated virtual environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -I scripts/download_data.py
python -I scripts/run_models.py
```

The default run writes the comparison tables and a JSON summary to `outputs/`. The tests use small synthetic paths to check credit totals, self-loop invariance, journey splitting and the positional baselines.
