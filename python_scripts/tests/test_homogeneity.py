"""Synthetic tests for the break test in preprocessing/homogeneity.py (no TFM data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from preprocessing.homogeneity import (merge_short_periods, months_between, period_masks,  # noqa: E402
                                       relative_break_test, smallest_detected_drop)


def test_months_between():
    assert months_between("1991-01", "1991-07") == 6
    assert months_between("2015-04", "2019-01") == 45


def test_merge_short_periods_keeps_long_periods():
    kept, dropped = merge_short_periods("2000-01", "2010-01", ["2003-01", "2006-01"], 12)
    assert kept == ["2003-01", "2006-01"]
    assert dropped == {}


def test_merge_short_periods_drops_the_date_next_to_the_shorter_neighbour():
    # periods: 36, 3, 24 and 57 months -> the 3-month period joins its shorter neighbour (24, on the right)
    kept, dropped = merge_short_periods("2000-01", "2010-01", ["2003-01", "2003-04", "2005-04"], 12)
    assert kept == ["2003-01", "2005-04"]
    assert dropped == {"2003-04": 3}


def test_period_masks_put_the_change_month_after():
    times = pd.date_range("2000-01-01", periods=24, freq="MS")
    before, after = period_masks(times, "2000-01", "2001-01", "2002-01")
    assert before.sum() == 12 and after.sum() == 12
    assert after[12] and not before[12]


def make_pair(step, spread_after=1.0, n=60, seed=1):
    """Reference with a seasonal cycle plus noise; candidate = 0.1 + 0.5 * reference + noise (+ step)."""
    rng = np.random.default_rng(seed)
    months = np.arange(2 * n)
    reference = 0.25 + 0.08 * np.sin(2 * np.pi * months / 12.0) + 0.02 * rng.standard_normal(2 * n)
    noise = 0.005 * rng.standard_normal(2 * n)
    noise[n:] = noise[n:] * spread_after
    candidate = 0.1 + 0.5 * reference + noise
    candidate[n:] = candidate[n:] + step
    before = months < n
    after = months >= n
    return candidate, reference, before, after


def test_no_break_when_the_candidate_only_has_another_scale():
    candidate, reference, before, after = make_pair(step=0.0)
    result = relative_break_test(candidate, reference, before, after, 12, 0.5, 0.05, 0.01)
    assert result["tested"]
    assert np.isclose(result["slope"], 0.5, atol=0.05)
    assert not result["mean_break"] and not result["variance_break"]


def test_finds_a_step_in_the_level():
    candidate, reference, before, after = make_pair(step=-0.02)
    result = relative_break_test(candidate, reference, before, after, 12, 0.5, 0.05, 0.01)
    assert result["mean_break"]
    assert np.isclose(result["level_change"], -0.02, atol=0.004)


def test_finds_a_change_in_the_spread():
    candidate, reference, before, after = make_pair(step=0.0, spread_after=4.0)
    result = relative_break_test(candidate, reference, before, after, 12, 0.5, 0.05, 0.01)
    assert result["variance_break"]
    assert not result["mean_break"]


def test_not_tested_with_short_periods_or_low_correlation():
    candidate, reference, before, after = make_pair(step=0.0)
    short_before = before.copy()
    short_before[:55] = False                                  # only 5 months left before
    result = relative_break_test(candidate, reference, short_before, after, 12, 0.5, 0.05, 0.01)
    assert not result["tested"]
    rng = np.random.default_rng(3)
    unrelated = rng.standard_normal(len(reference))
    result = relative_break_test(unrelated, reference, before, after, 12, 0.5, 0.05, 0.01)
    assert not result["tested"]
    assert "Spearman" in result["reason"]


def test_result_class():
    from preprocessing.homogeneity import result_class
    base = {"tested": True, "mean_break": False, "variance_break": False}
    assert result_class({"tested": False, "mean_break": False, "variance_break": False}) == 0
    assert result_class(base) == 1
    assert result_class({"tested": True, "mean_break": True, "variance_break": False}) == 2
    assert result_class({"tested": True, "mean_break": False, "variance_break": True}) == 3
    assert result_class({"tested": True, "mean_break": True, "variance_break": True}) == 4


def test_test_all_dates_finds_the_step_only_at_its_date():
    from preprocessing.homogeneity import test_all_dates
    times = pd.date_range("2000-01-01", periods=120, freq="MS")
    candidate, reference, before, after = make_pair(step=0.0, n=60)
    candidate[60:] = candidate[60:] - 0.02                      # step in 2005-01
    results = test_all_dates(candidate, reference, times, ["2002-07", "2005-01", "2007-07"], "2000-01",
                             "2010-01", 12, 0.5, 0.05, 0.01)
    assert len(results) == 3
    assert results[1]["mean_break"]
    assert not results[0]["mean_break"] and not results[2]["mean_break"]


def make_two_products(noise):
    """Reference with a yearly cycle, and a candidate that follows it with some noise (60 + 60 months)."""
    random = np.random.default_rng(0)
    months = np.arange(120)
    reference = 0.25 + 0.08 * np.sin(2 * np.pi * months / 12) + random.normal(0, 0.01, 120)
    candidate = 0.10 + 0.5 * reference + random.normal(0, noise, 120)
    return candidate, reference, months < 60, months >= 60


def test_smallest_detected_drop_grows_with_the_noise():
    steps = np.arange(1, 81) * 0.0005
    candidate, reference, before, after = make_two_products(0.002)
    low_noise = smallest_detected_drop(candidate, reference, before, after, steps, 12, 0.5, 0.05, 0.01)
    candidate, reference, before, after = make_two_products(0.008)
    high_noise = smallest_detected_drop(candidate, reference, before, after, steps, 12, 0.5, 0.05, 0.01)
    assert 0 < low_noise < high_noise


def test_smallest_detected_drop_does_not_depend_on_a_step_already_present():
    steps = np.arange(1, 81) * 0.0005
    candidate, reference, before, after = make_two_products(0.004)
    without_step = smallest_detected_drop(candidate, reference, before, after, steps, 12, 0.5, 0.05, 0.01)
    with_step = candidate.copy()
    with_step[after] = with_step[after] - 0.01
    result = smallest_detected_drop(with_step, reference, before, after, steps, 12, 0.5, 0.05, 0.01)
    assert abs(result - without_step) <= 0.001


def test_smallest_detected_drop_is_nan_when_the_date_cannot_be_tested():
    candidate, reference, before, after = make_two_products(0.002)
    after[70:] = False   # only 10 months after the date
    assert np.isnan(smallest_detected_drop(candidate, reference, before, after, [0.01], 12, 0.5, 0.05, 0.01))
