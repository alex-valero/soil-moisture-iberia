"""Synthetic tests for the dominant period of a ROCK-PCA component (rock_pca.pipeline)."""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from rock_pca.pipeline import _period_label, dominant_period_months  # noqa: E402


def test_dominant_period_of_annual_and_semiannual_analytic_signals():
    t = np.arange(180)                                   # 15 years of monthly values
    for period in (12.0, 6.0, 36.0):
        z = np.exp(2j * np.pi * t / period)              # analytic signal: real = cos, imag = sin
        assert abs(dominant_period_months(z.real, z.imag) - period) < 1e-9


def test_dominant_period_ignores_the_mean_and_uses_the_time_step():
    t = np.arange(360)                                   # dekads would use a time step below 1 month
    z = 5.0 + np.exp(2j * np.pi * t / 24)                # a constant offset must not count
    assert abs(dominant_period_months(z.real, z.imag, dt_months=0.5) - 12.0) < 1e-9


def test_period_labels():
    assert _period_label(12.0, 180) == "annual"
    assert _period_label(6.0, 180) == "semiannual"
    assert _period_label(30.0, 180) == "interannual"
    assert _period_label(90.0, 180) == "trend-like"
