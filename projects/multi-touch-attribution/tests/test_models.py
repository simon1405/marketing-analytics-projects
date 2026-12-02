"""Properties the models must satisfy, checked on small synthetic journeys.

These run without the real dataset. The efficiency and invariance checks here
are the same ones reported on the validation slide of the deck.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mta.data import build_journeys                 # noqa: E402
from mta.heuristics import heuristic_attribution    # noqa: E402
from mta.markov import MarkovChain                  # noqa: E402
from mta.shapley import mask_totals, shapley_values, subset_sum  # noqa: E402


def write_log(tmp_path, rows):
    """rows: (cookie, channel, converts) in order; one row per touchpoint."""
    records = []
    for i, (cookie, channel, converts) in enumerate(rows):
        records.append({
            "cookie": cookie,
            "time": f"2018-07-01T{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}Z",
            "interaction": "conversion" if converts else "impression",
            "conversion": 1 if converts else 0,
            "conversion_value": 2.5 if converts else 0,
            "channel": channel,
        })
    path = tmp_path / "log.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path


SAMPLE = [
    ("u1", "A", 0), ("u1", "B", 1),
    ("u2", "A", 0), ("u2", "A", 0), ("u2", "C", 1),
    ("u3", "B", 0), ("u3", "C", 0),
    ("u4", "C", 1),
    ("u5", "A", 0), ("u5", "B", 0), ("u5", "C", 1),
    ("u6", "B", 0),
]


@pytest.fixture
def journeys(tmp_path):
    return build_journeys(write_log(tmp_path, SAMPLE))


def test_journeys_split_at_each_conversion(tmp_path):
    D = build_journeys(write_log(tmp_path, [
        ("u1", "A", 0), ("u1", "B", 1), ("u1", "C", 0), ("u1", "A", 1),
    ]))
    assert D["n_j"] == 2
    assert D["j_conv"].tolist() == [True, True]
    assert D["j_len"].tolist() == [2, 2]


def test_unconverted_tail_is_kept(tmp_path):
    D = build_journeys(write_log(tmp_path, [
        ("u1", "A", 0), ("u1", "B", 1), ("u1", "C", 0),
    ]))
    assert D["n_j"] == 2
    assert D["j_conv"].tolist() == [True, False]


def test_shapley_satisfies_efficiency(journeys):
    n = len(journeys["channels"])
    phi = shapley_values(
        mask_totals(journeys, journeys["j_conv"].astype(float), n), n)
    assert phi.sum() == pytest.approx(journeys["j_conv"].sum())


def test_shapley_gives_an_unused_channel_nothing(tmp_path):
    D = build_journeys(write_log(tmp_path, SAMPLE + [("u7", "D", 0)]))
    n = len(D["channels"])
    phi = shapley_values(mask_totals(D, D["j_conv"].astype(float), n), n)
    assert D["channels"][3] == "D"
    assert phi[3] == pytest.approx(0.0)


def test_subset_sum_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 4
    v = rng.random(1 << n)
    out = subset_sum(v, n)
    for s in range(1 << n):
        expected = sum(v[t] for t in range(1 << n) if t & s == t)
        assert out[s] == pytest.approx(expected)


def test_markov_removal_effect_ignores_self_loops(journeys):
    """At order 1 a repeated same-channel touch cannot change the result."""
    collapsed, _ = MarkovChain(journeys, order=1, collapse=True).removal_effects()
    raw, _ = MarkovChain(journeys, order=1, collapse=False).removal_effects()
    assert collapsed == pytest.approx(raw, abs=1e-12)


def test_markov_baseline_matches_observed_conversion_rate(journeys):
    _, baseline = MarkovChain(journeys, order=1).removal_effects()
    assert baseline == pytest.approx(journeys["j_conv"].mean())


def test_markov_attribution_sums_to_total(journeys):
    total = float(journeys["j_conv"].sum())
    credit, _, _ = MarkovChain(journeys, order=1).attribution(total)
    assert credit.sum() == pytest.approx(total)


def test_removing_the_only_channel_costs_every_conversion(tmp_path):
    D = build_journeys(write_log(tmp_path, [
        ("u1", "A", 1), ("u2", "A", 0), ("u3", "A", 1),
    ]))
    effects, _ = MarkovChain(D, order=1).removal_effects()
    assert effects[0] == pytest.approx(1.0)


def test_heuristics_each_sum_to_total_conversions(journeys):
    total = journeys["j_conv"].sum()
    for name, credit in heuristic_attribution(journeys).items():
        assert credit.sum() == pytest.approx(total), name


def test_first_and_last_touch_differ_on_the_right_channels(journeys):
    out = heuristic_attribution(journeys)
    channels = journeys["channels"]
    first = dict(zip(channels, out["First touch"]))
    last = dict(zip(channels, out["Last touch"]))
    # Converting journeys: A>B, A>A>C, C, A>B>C -> first A,A,C,A ; last B,C,C,C
    assert first == pytest.approx({"A": 3.0, "B": 0.0, "C": 1.0})
    assert last == pytest.approx({"A": 0.0, "B": 1.0, "C": 3.0})
