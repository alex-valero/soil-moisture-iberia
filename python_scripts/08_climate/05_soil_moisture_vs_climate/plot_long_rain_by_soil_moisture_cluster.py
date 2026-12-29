"""
E-OBS precipitation of 1991-2024 for each Ward cluster of the soil moisture trend (1-year window), to see
2010-2024 in a longer context: was 2010-2018 unusually wet in the south, or 2019-2024 unusually dry?
(step 2 of the check of wet years, decided on 18-nov-2026).

Choices (decided on 18-nov-2026):
  - Period 1991-2024 (the one CCI would have if the series were extended).
  - Clusters: Ward of the soil moisture STL trend with the 1-year window (13 months), 2010-2024, as in
    plot_trend_by_soil_moisture_cluster.py; ERA5-Land and CCI clusters in separate figures. The rain of
    each cluster is the simple mean of its pixels with E-OBS data.
  - Shown together:
      bars: total precipitation of each hydrological year (October to September; the bar of 2024 is
            October 2023 - September 2024), minus the mean of all the hydrological years 1991/92-2023/24;
      line: STL trend with the 1-year window of the 1991-2024 monthly series (same settings as the other
            STL: periodic seasonal, not robust), centred (minus its mean over 1991-2024), in mm per year
            (mean daily rate x 365.25).
    Both are centred on 1991-2024, so "0" here is the 1991-2024 mean, not the 2010-2024 one.
  - Dashed line: the same STL trend without the 56 pixels flagged as far from every rain gauge in
    2011-2024 (all in Portugal), as a check of the station network.
  - Grey band: 2010-2024, the period of the soil moisture data.
Note: this STL is computed on 1991-2024, so in 2010-2024 it is not exactly the saved 2010-2024 one (the
periodic seasonal part is the mean of each calendar month over the whole period).

Input:
    Data\\climate\\processed\\eobs_rr_monthly_1991_2024.nc   (make_eobs_rr_monthly_1991_2024.py)
Output:
    figures\\climate\\long_rain\\rain_1991_2024_by_<product>_cluster_1y.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_long_rain_by_soil_moisture_cluster.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS, apply_mask, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
WINDOW_YEARS = 1
N_CLUSTERS = 3
DAYS_PER_YEAR = 365.25
RAIN_PATH = config.CLIMATE_PROCESSED / "eobs_rr_monthly_1991_2024.nc"
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
SOIL_MOISTURE_PERIOD = ("2010-01-01", "2024-12-31")
OUT_DIR = config.FIGURES_DIR / "climate" / "long_rain"

# ---------------- 1. Rain 1991-2024: STL trend (1 year) and hydrological-year totals ----------------
mask = load_mask()
rain = xr.open_dataset(RAIN_PATH)["rr"].astype("float64").load()
rain = apply_mask(rain, mask)
decomposition = stl_cube(rain, trend_window_from_years(WINDOW_YEARS))
verify_stl_cube(decomposition, rain)
rain_time = rain["time"].values
rain_trend = decomposition["trend"].values                          # (time, lat, lon), mm/day

times = pd.DatetimeIndex(rain_time)
days = times.days_in_month.values.astype("float64")
hydrological_year = times.year.values + (times.month.values >= 10)  # Oct-Dec belong to the next year
years = np.arange(1992, 2025)                                       # 1991/92 ... 2023/24, complete years
monthly_totals = rain.values * days[:, None, None]                  # mm per month
annual_totals = np.full((len(years),) + monthly_totals.shape[1:], np.nan)
for i in range(len(years)):
    rows = hydrological_year == years[i]
    assert rows.sum() == 12
    annual_totals[i] = monthly_totals[rows].sum(axis=0)
flagged_map = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1

# ---------------- 2. One figure per product ----------------
for product in PRODUCTS_TO_RUN:
    soil_trend = load_stl_cube(stl_result_path(product, WINDOW_YEARS))["trend"]
    soil_curves, valid = pixel_curves(soil_trend)
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(soil_curves)), N_CLUSTERS))
    cluster_map = values_to_map(labels, valid)
    print(f"{product}: cluster sizes {np.bincount(labels).tolist()}")

    rows = []
    for c in range(N_CLUSTERS):
        in_cluster = cluster_map == c
        with_rain = in_cluster & np.isfinite(rain_trend).all(axis=0)
        not_flagged = with_rain & ~flagged_map
        trend_mean = rain_trend[:, with_rain].mean(axis=1) * DAYS_PER_YEAR
        trend_mean_not_flagged = rain_trend[:, not_flagged].mean(axis=1) * DAYS_PER_YEAR
        annual_mean = annual_totals[:, with_rain].mean(axis=1)
        trend_other = None
        if int((with_rain & flagged_map).sum()) > 0:
            trend_other = trend_mean_not_flagged - trend_mean_not_flagged.mean()
        rows.append({
            "label": f"cluster {c + 1}: E-OBS precipitation, {int(with_rain.sum())} pixels "
                     f"({int((with_rain & flagged_map).sum())} flagged); mean year {annual_mean.mean():.0f} mm",
            "years": years,
            "annual": annual_mean - annual_mean.mean(),
            "time": rain_time,
            "trend": trend_mean - trend_mean.mean(),
            "trend_other": trend_other,
            "trend_other_label": "STL trend without flagged pixels",
            "units": "mm per year",
        })
        print(f"   cluster {c + 1}: {int(with_rain.sum())} pixels, mean hydrological year {annual_mean.mean():.0f} mm")

    title = (f"E-OBS precipitation 1991-2024, centred on 1991-2024, by Ward cluster of the "
             f"{PRODUCTS[product]['label']} soil moisture trend (1 year, 2010-2024; grey band)")
    path = OUT_DIR / f"rain_1991_2024_by_{product}_cluster_1y.png"
    print("saved:", plots_soil_moisture_vs_climate.plot_long_rain_by_cluster(
        soil_trend["lat"].values, soil_trend["lon"].values, cluster_map, rows, SOIL_MOISTURE_PERIOD, title,
        str(path)))
