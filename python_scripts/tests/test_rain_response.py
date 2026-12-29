"""Synthetic tests for soil/rain_response.py (no TFM data needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from soil.rain_response import (fit_line, mean_of_previous_months, monthly_anomalies,  # noqa: E402
                                rain_response, remove_linear_trend)


def test_monthly_anomalies_remove_the_calendar_month_mean():
    months = np.tile(np.arange(1, 13), 3)                     # 3 years
    seasonal = np.sin(2 * np.pi * months / 12.0)
    values = np.column_stack([seasonal + 5.0, 2 * seasonal])
    anomalies = monthly_anomalies(values, months)
    assert np.allclose(anomalies, 0.0)


def test_mean_of_previous_months():
    values = np.arange(20, dtype="float64")[:, None]           # 0, 1, 2, ... (one pixel)
    rain_3 = mean_of_previous_months(values, 0, 2)
    assert np.isnan(rain_3[1, 0])
    assert rain_3[2, 0] == 1.0                                  # mean of 0, 1, 2
    dryness = mean_of_previous_months(values, 3, 14)
    assert np.isnan(dryness[13, 0])
    assert dryness[14, 0] == np.mean(np.arange(0, 12))         # months 0..11 for t = 14


def test_fit_line_and_remove_linear_trend():
    x = np.arange(10, dtype="float64")
    intercept, slope = fit_line(x, 3.0 + 2.0 * x)
    assert np.isclose(intercept, 3.0) and np.isclose(slope, 2.0)
    assert np.allclose(remove_linear_trend(3.0 + 2.0 * x), 0.0)


def test_rain_response_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    n_months = 166
    rain_3 = rng.normal(size=(n_months, 1))
    dryness = rng.normal(size=(n_months, 1))
    soil = 0.02 * rain_3 + 0.01 * dryness                      # b = 0.02, effect of D = 0.01
    result = rain_response(soil, rain_3, dryness)
    assert abs(result["b"][0] - 0.02) < 0.002
    assert abs(result["c"][0] - 0.01) < 0.002
    assert abs(result["c_detrended"][0] - 0.01) < 0.002


def test_detrending_removes_a_common_drift():
    # Residual and dryness both drift down in time, with no month-to-month relation: c > 0 by the
    # drift alone, c_detrended close to 0.
    rng = np.random.default_rng(1)
    n_months = 166
    time = np.arange(n_months, dtype="float64")
    rain_3 = rng.normal(size=(n_months, 1))
    dryness = (-0.01 * time + rng.normal(size=n_months))[:, None]
    soil = 0.02 * rain_3 + (-0.0001 * time + 0.001 * rng.normal(size=n_months))[:, None]
    result = rain_response(soil, rain_3, dryness)
    assert result["c"][0] > 0.0005
    assert abs(result["c_detrended"][0]) < 0.0003


def test_pixel_with_nan_is_skipped():
    series = np.ones((20, 2))
    series[:, 0] = np.arange(20)
    rain = np.column_stack([np.arange(20.0), np.full(20, np.nan)])
    result = rain_response(series, rain, series)
    assert np.isnan(result["b"][1]) and np.isnan(result["residual"][:, 1]).all()


def test_asymmetric_response_recovers_both_sides():
    from soil.rain_response import asymmetric_response
    rng = np.random.default_rng(2)
    n_months = 166
    time = np.arange(n_months, dtype="float64")
    dryness = rng.normal(size=(n_months, 1))
    residual = 0.02 * np.minimum(dryness, 0.0) + 0.005 * np.maximum(dryness, 0.0)
    result = asymmetric_response(residual, dryness, with_time=False)
    assert abs(result["c_dry"][0] - 0.02) < 1e-9 and abs(result["c_wet"][0] - 0.005) < 1e-9

    # A drift in time added to the residual: only the version with time recovers the slopes
    drifting = residual + (-0.0001 * time)[:, None]
    result = asymmetric_response(drifting, dryness, with_time=True)
    assert abs(result["c_dry"][0] - 0.02) < 1e-9 and abs(result["c_wet"][0] - 0.005) < 1e-9


def test_asymmetric_response_needs_months_on_both_sides():
    from soil.rain_response import asymmetric_response
    dryness = np.full((50, 1), -1.0)
    dryness[:5] = 1.0                                         # only 5 wet months
    residual = np.zeros((50, 1))
    result = asymmetric_response(residual, dryness, with_time=False)
    assert np.isnan(result["c_dry"][0]) and result["n_wet_months"][0] == 5
