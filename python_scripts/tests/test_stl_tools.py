"""
Tests of stl_tools with SYNTHETIC data (they do not need the TFM files).

Run from python_scripts:   python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Let Python find the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from stl_tools.decompose import stl_cube, stl_series, trend_window_from_years, window_name  # noqa: E402
from stl_tools.diagnostics import seasonal_leak, summarize  # noqa: E402
from stl_tools.pixels import (file_safe_name, nearest_valid_pixel, pixel_largest_drop,  # noqa: E402
                              pixel_lowest_observed)
from stl_tools.results import load_stl_cube, save_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402

N = 180
T = np.arange(N)
MONTHS = (T % 12) + 1


def synthetic(seed=0, noise=0.3, trend_slope=0.02, seas_amp=3.0, seas_growth=0.0):
    """y = linear trend + annual cycle (optionally with growing amplitude) + noise."""
    rng = np.random.default_rng(seed)
    trend = trend_slope * T
    amplitude = seas_amp * (1 + seas_growth * T / N)
    seasonal = amplitude * np.sin(2 * np.pi * T / 12)
    return trend + seasonal + noise * rng.standard_normal(N), trend, seasonal


def test_trend_window_from_years_is_odd_and_matches_plan():
    assert trend_window_from_years(1) == 13
    assert trend_window_from_years(3) == 37
    assert trend_window_from_years(5) == 61
    assert trend_window_from_years(7) == 85
    for years in np.arange(1, 10, 0.5):
        assert trend_window_from_years(years) % 2 == 1


def test_window_names():
    assert window_name(1) == "1 year"
    assert window_name(3) == "3 years"
    assert window_name(5) == "5 years"


@pytest.mark.parametrize("trend_window, seasonal", [(61, 4), (61, 8), (60, "periodic"), (11, "periodic")])
def test_invalid_settings_rejected(trend_window, seasonal):
    y, _, _ = synthetic()
    with pytest.raises(ValueError):
        stl_series(y, trend_window, seasonal=seasonal)


@pytest.mark.parametrize("trend_window, seasonal, robust", [(61, "periodic", False), (37, 7, False),
                                                            (61, "periodic", True)])
def test_components_add_up_exactly(trend_window, seasonal, robust):
    y, _, _ = synthetic()
    t, s, r = stl_series(y, trend_window, seasonal=seasonal, robust=robust)
    assert np.max(np.abs(t + s + r - y)) < 1e-10


def test_periodic_seasonal_repeats_every_12_months():
    y, _, _ = synthetic(seas_growth=0.5)
    _, s, _ = stl_series(y, 61)
    assert np.allclose(s[12:], s[:-12], atol=1e-12)


def test_recovers_known_trend_and_cycle():
    y, trend, seasonal = synthetic(noise=0.3)
    t, s, r = stl_series(y, 61)
    assert np.corrcoef(t, trend)[0, 1] > 0.99
    assert np.corrcoef(s, seasonal)[0, 1] > 0.99
    assert 0.6 * 0.3 < r.std() < 1.4 * 0.3          # the residual is ~ the noise we added
    assert seasonal_leak(r, MONTHS) < 0.5


def test_periodic_vs_flexible_seasonal_with_growing_amplitude():
    y, _, _ = synthetic(seas_growth=1.0, noise=0.1)
    _, s_periodic, _ = stl_series(y, 61)
    _, s_flexible, _ = stl_series(y, 61, seasonal=7)
    # the flexible cycle follows the growth of the amplitude; the periodic one does not
    first_two_years = slice(0, 24)
    last_two_years = slice(-24, None)
    assert np.ptp(s_flexible[last_two_years]) > 1.3 * np.ptp(s_flexible[first_two_years])
    assert np.ptp(s_periodic[last_two_years]) == pytest.approx(np.ptp(s_periodic[first_two_years]))


def test_linear_without_robust():
    """STL(a*y + b): trend = a*T + b, seasonal and residual = a*S, a*R. Justifies standardizing before or after."""
    y, _, _ = synthetic(seed=3)
    t0, s0, r0 = stl_series(y, 61)
    a, b = 7.5, -2.0
    t1, s1, r1 = stl_series(a * y + b, 61)
    assert np.allclose(t1, a * t0 + b, atol=1e-8)
    assert np.allclose(s1, a * s0, atol=1e-8)
    assert np.allclose(r1, a * r0, atol=1e-8)


def test_nan_rejected():
    y, _, _ = synthetic()
    y[10] = np.nan
    with pytest.raises(ValueError):
        stl_series(y, 61)


def make_cube(seed=0):
    """Small (time, 3, 4) cube with 3 complete pixels and NaN elsewhere."""
    time = pd.date_range("2010-01-01", periods=N, freq="MS")
    cube = np.full((N, 3, 4), np.nan)
    for i, j in [(0, 0), (1, 2), (2, 3)]:
        cube[:, i, j] = synthetic(seed=seed + 10 * i + j)[0]
    coords = {"time": time, "lat": [40.0, 40.25, 40.5], "lon": [-4.0, -3.75, -3.5, -3.25]}
    return xr.DataArray(cube, dims=("time", "lat", "lon"), coords=coords)


def test_cube_matches_series_and_keeps_nan_outside_mask():
    cube = make_cube()
    ds = stl_cube(cube, 61)
    t, s, r = stl_series(cube.values[:, 1, 2], 61)
    assert np.allclose(ds["trend"].values[:, 1, 2], t)
    assert np.allclose(ds["seasonal"].values[:, 1, 2], s)
    assert np.isnan(ds["resid"].values[:, 0, 1]).all()


def test_cube_rejects_partial_gaps():
    cube = make_cube()
    cube[5, 0, 0] = np.nan
    with pytest.raises(ValueError):
        stl_cube(cube, 61)


def test_summarize_reports_exact_additivity_and_no_residual_cycle():
    y, _, _ = synthetic()
    t, s, r = stl_series(y, 61)
    d = summarize(y, t, s, r, MONTHS)
    assert d["add_err"] < 1e-10
    assert d["leak"] < 0.5
    assert 0 < d["var_trend"] < 1 and 0 < d["var_seasonal"] < 1


def test_nearest_valid_pixel_ignores_invalid_cells():
    lat, lon = np.array([40.0, 40.25, 40.5]), np.array([-4.0, -3.75, -3.5])
    valid = np.zeros((3, 3), bool)
    valid[2, 2] = True
    mask = xr.DataArray(valid, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    pixel = nearest_valid_pixel(mask, 40.0, -4.0, "x")      # the point falls in an invalid cell
    assert (pixel["ilat"], pixel["ilon"]) == (2, 2)


def test_pixel_lowest_observed_uses_only_requested_years():
    lat, lon = np.array([40.0, 40.25]), np.array([-4.0, -3.75])
    mask = xr.DataArray(np.ones((2, 2), bool), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    time = pd.date_range("2010-01-01", periods=N, freq="MS")
    g = np.ones((N, 2, 2))
    g[:, 0, 1] = 0.2                                              # always poorly observed...
    g[(time.year >= 2015) & (time.year <= 2019), 1, 0] = 0.1      # ...but this one is worse in 2015-2019
    gap = xr.DataArray(g, dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon})
    pixel = pixel_lowest_observed(gap, mask, (2015, 2019), "g")
    assert (pixel["ilat"], pixel["ilon"]) == (1, 0)


def test_pixel_largest_drop_ignores_never_observed_pixels():
    lat, lon = np.array([40.0, 40.25]), np.array([-4.0, -3.75])
    mask = xr.DataArray(np.ones((2, 2), bool), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    time = pd.date_range("2010-01-01", periods=N, freq="MS")
    low = (time.year >= 2015) & (time.year <= 2019)
    g = np.ones((N, 2, 2))
    g[:, 0, 0] = 0.0                      # never observed: must not be chosen even though its mean is the lowest
    g[low, 0, 1] = 0.6                    # drops 0.4
    g[low, 1, 0] = 0.3                    # drops 0.7  <- the one that loses the most
    gap = xr.DataArray(g, dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon})
    pixel = pixel_largest_drop(gap, mask, (2015, 2019), (2020, 2024), "d")
    assert (pixel["ilat"], pixel["ilon"]) == (1, 0)


def test_file_safe_name_is_descriptive_and_filename_safe():
    assert file_safe_name("Norte (meseta norte)") == "norte"
    assert file_safe_name("Sin observaciones CCI") == "sin_observaciones_cci"
    assert file_safe_name("Pierde observaciones 2015-2019") == "pierde_observaciones_2015-2019"
    assert file_safe_name("Sur (Guadalquivir)") == "sur"


def test_verify_stl_cube_and_save_load_roundtrip(tmp_path):
    cube = make_cube()
    ds = stl_cube(cube, 61)
    verify_stl_cube(ds, cube)                              # does not raise
    bad = ds.copy(deep=True)
    bad["trend"] = bad["trend"] + 1e-3
    with pytest.raises(ValueError):
        verify_stl_cube(bad, cube)                         # the sum no longer reproduces the series
    nan_moved = ds.copy(deep=True)
    nan_moved["resid"].values[:, 0, 1] = 0.0               # fills where there was NaN
    with pytest.raises(ValueError):
        verify_stl_cube(nan_moved, cube)
    path = save_stl_cube(ds, str(tmp_path / "sub" / "x.nc"))
    back = load_stl_cube(path)
    for component in ["trend", "seasonal", "resid"]:
        assert np.array_equal(np.nan_to_num(back[component].values, nan=-9),
                              np.nan_to_num(ds[component].values, nan=-9))
    assert stl_result_path("cci", 5, folder="out").endswith("cci_monthly_stl_5y.nc")
