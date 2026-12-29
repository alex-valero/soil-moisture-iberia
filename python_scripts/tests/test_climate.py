"""
Tests of the precipitation totals and of the conservative regrid, with SYNTHETIC data.

Run from python_scripts:   python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from climate.precipitation import (annual_totals, monthly_totals_from_daily,  # noqa: E402
                                   monthly_totals_from_mean_daily_metres)
from preprocessing.regrid import conservative_regrid, overlap_weights_1d  # noqa: E402


def test_monthly_totals_from_daily():
    time = pd.date_range("2012-01-01", "2012-03-31", freq="D")
    daily = xr.DataArray(np.ones((len(time), 1, 2)), dims=["time", "lat", "lon"],
                         coords={"time": time, "lat": [40.0], "lon": [0.0, 1.0]})
    daily[40, 0, 1] = np.nan                       # one missing day in February, second cell
    monthly = monthly_totals_from_daily(daily)
    assert monthly.sizes["time"] == 3
    assert monthly[:, 0, 0].values.tolist() == [31.0, 29.0, 31.0]   # 2012 is a leap year
    assert np.isnan(monthly[1, 0, 1].values)        # no partial sum
    assert monthly[2, 0, 1].values == 31.0


def test_monthly_means_from_daily():
    from climate.monthly import monthly_means_from_daily

    time = pd.date_range("2012-01-01", "2012-03-31", freq="D")
    values = np.arange(len(time), dtype=float)
    daily = xr.DataArray(np.stack([values, values], axis=1)[:, None, :], dims=["time", "lat", "lon"],
                         coords={"time": time, "lat": [40.0], "lon": [0.0, 1.0]})
    daily[40, 0, 1] = np.nan                       # one missing day in February, second cell
    monthly = monthly_means_from_daily(daily)
    assert monthly.sizes["time"] == 3
    assert monthly[:, 0, 0].values.tolist() == [15.0, 45.0, 75.0]   # mean of days 0-30, 31-59, 60-90
    assert np.isnan(monthly[1, 0, 1].values)        # no partial mean
    assert monthly[2, 0, 1].values == 75.0


def test_standardized_monthly_anomalies():
    from climate.monthly import standardized_monthly_anomalies

    time = pd.date_range("2011-01-01", "2012-12-01", freq="MS")
    seasonal = np.tile(np.arange(12.0), 2)
    jump = np.array([0.0] * 12 + [2.0] * 12)               # second year 2 units higher every month
    field = xr.DataArray((seasonal + jump)[:, None, None], dims=["time", "lat", "lon"],
                         coords={"time": time, "lat": [40.0], "lon": [0.0]})
    zanom, std = standardized_monthly_anomalies(field)
    # anomalies are -1 then +1; one std per pixel over the 24 months (ddof=0) = 1
    assert np.isclose(std.values[0, 0], 1.0)
    assert np.allclose(zanom[:12, 0, 0].values, -1.0) and np.allclose(zanom[12:, 0, 0].values, 1.0)


def test_spatial_correlation():
    from climate.compare import spatial_correlation

    map_a = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]])
    map_b = np.array([[2.0, 4.0, 0.0], [6.0, 8.0, 100.0]])
    pixels = np.array([[True, True, False], [True, True, True]])
    pearson, spearman, n = spatial_correlation(map_a, map_b, pixels)
    assert n == 5 and np.isclose(spearman, 1.0) and pearson < 1.0   # monotonic but not linear
    pixels[0, 2] = True                                            # a NaN pixel selected -> error
    try:
        spatial_correlation(map_a, map_b, pixels)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_sign_agreement_classes_and_flat_limit():
    from climate.trends import (BOTH_DOWN, BOTH_UP, FLAT, SOIL_DOWN_CLIMATE_UP, SOIL_UP_CLIMATE_DOWN,
                                flat_limit, sign_agreement_classes)

    soil = np.array([[-1.0, 2.0, 3.0, -4.0, 0.1, 5.0]])
    climate = np.array([[-2.0, 1.0, -1.0, 3.0, 5.0, 9.0]])
    pixels = np.array([[True, True, True, True, True, False]])
    classes = sign_agreement_classes(soil, climate, pixels)
    assert classes.tolist() == [[BOTH_DOWN, BOTH_UP, SOIL_UP_CLIMATE_DOWN, SOIL_DOWN_CLIMATE_UP, BOTH_UP, 0]]
    classes = sign_agreement_classes(soil, climate, pixels, soil_flat_limit=0.5, climate_flat_limit=1.5)
    assert classes.tolist() == [[BOTH_DOWN, FLAT, FLAT, SOIL_DOWN_CLIMATE_UP, FLAT, 0]]
    assert np.isclose(flat_limit(soil, pixels, 50.0), 2.0)   # median of |-1|, 2, 3, |-4|, 0.1


def test_monthly_totals_from_mean_daily_metres_and_annual():
    time = pd.date_range("2011-01-01", "2011-12-01", freq="MS")
    mean_daily = xr.DataArray(np.full(12, 0.002), dims=["time"], coords={"time": time})   # 2 mm per day
    monthly = monthly_totals_from_mean_daily_metres(mean_daily)
    assert np.isclose(monthly[0].values, 62.0) and np.isclose(monthly[1].values, 56.0)
    annual = annual_totals(monthly)
    assert np.isclose(annual.values[0], 2 * 365)


def test_conservative_regrid_keeps_constant_and_mean():
    # 0.1 deg source over a 0.5 x 0.5 deg square -> 0.25 deg target (2 x 2 cells)
    src_lat = np.arange(40.45, 39.99, -0.1)
    src_lon = np.arange(0.05, 0.5, 0.1)
    tgt_lat = np.array([40.375, 40.125])
    tgt_lon = np.array([0.125, 0.375])
    lat_weights = overlap_weights_1d(src_lat, tgt_lat)
    lon_weights = overlap_weights_1d(src_lon, tgt_lon)

    constant = xr.DataArray(np.full((len(src_lat), len(src_lon)), 3.0), dims=["latitude", "longitude"],
                            coords={"latitude": src_lat, "longitude": src_lon})
    result = conservative_regrid(constant, lat_weights, lon_weights, "latitude", "longitude",
                                 tgt_lat, tgt_lon, "lat", "lon")
    assert np.allclose(result.values, 3.0)

    random_field = constant.copy(data=np.random.default_rng(0).random(constant.shape))
    result = conservative_regrid(random_field, lat_weights, lon_weights, "latitude", "longitude",
                                 tgt_lat, tgt_lon, "lat", "lon")
    assert np.isclose(result.values.mean(), random_field.values.mean())   # equal-area cells


def test_station_distances():
    from climate.stations import active_in_year, great_circle_km, nearest_station_distance

    # one degree of latitude is about 111.2 km on a sphere of radius 6371 km
    assert np.isclose(great_circle_km(40.0, 0.0, 41.0, 0.0), 111.19, atol=0.01)
    distance = nearest_station_distance(np.array([40.0]), np.array([0.0, 2.0]),
                                         np.array([41.0, 40.0]), np.array([0.0, 2.0]))
    assert np.isclose(distance[0, 0], 111.19, atol=0.01)   # nearest is the one 1 degree north
    assert distance[0, 1] == 0.0                            # a station on the pixel centre
    stations = {"start": np.array([20000101, 20110101]), "stop": np.array([20101231, 20241231])}
    assert active_in_year(stations, 2010).tolist() == [True, False]
    assert active_in_year(stations, 2011).tolist() == [False, True]

    from climate.stations import worst_distance
    distances = {2011: np.array([[10.0, 70.0]]), 2012: np.array([[65.0, 20.0]])}
    assert worst_distance(distances, [2011, 2012]).tolist() == [[65.0, 70.0]]
    assert worst_distance(distances, [2012]).tolist() == [[65.0, 20.0]]


def test_anomalies_correlation_and_classes():
    from climate.precipitation import correlation_maps, monthly_anomalies
    from climate.stations import distance_class

    time = pd.date_range("2011-01-01", "2012-12-01", freq="MS")
    seasonal = np.tile(np.arange(12.0), 2)
    field = xr.DataArray(seasonal[:, None, None] + np.array([0.0] * 12 + [1.0] * 12)[:, None, None],
                         dims=["time", "lat", "lon"], coords={"time": time, "lat": [40.0], "lon": [0.0]})
    anomalies = monthly_anomalies(field)
    assert np.allclose(anomalies[:12, 0, 0].values, -0.5) and np.allclose(anomalies[12:, 0, 0].values, 0.5)

    pearson, spearman = correlation_maps(anomalies, 3 * anomalies + 1)
    assert np.isclose(pearson[0, 0], 1.0) and np.isclose(spearman[0, 0], 1.0)
    assert distance_class(np.array([10.0, 40.0, 59.9, 60.0, 100.0]), [40.0, 60.0]).tolist() == [0, 1, 1, 2, 2]
