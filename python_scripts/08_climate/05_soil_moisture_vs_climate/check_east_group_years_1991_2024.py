"""
Does soil moisture recover in the eastern Ward group after 2013/14? Yearly soil moisture of ERA5-Land and
CCI and E-OBS precipitation of the eastern group, by hydrological year (October-September), 1991/92 to
2023/24.

Question (28-dec-2026): in CCI the eastern group does not seem to recover after 2014 either, as in
the south-west. Is that so, and does ERA5-Land show the same?

Choices (as in plot_long_soil_moisture_rain_by_cluster.py, Section 4.5):
  - Group: eastern Ward group of 1991-2024 (STL trend, 1-year window, 3 groups numbered by size:
    0 north and west, 1 south-west, 2 east). Main result with the groups of ERA5-Land; the groups of CCI
    are the check.
  - Soil moisture of a year: mean of its 12 months; group value: simple mean of the pixels of the group.
    Anomaly = value minus the mean of the 33 hydrological years 1991/92-2023/24.
  - Precipitation: E-OBS total of the hydrological year (mm), simple mean of the pixels of the group with
    data in every month.
  - "Before" = 1991/92-2012/13 (22 years); "since 2013/14" = 2013/14-2023/24 (11 years).

Output (new table, nothing else is written):
    Data\\climate\\processed\\east_group_hydrological_years_1992_2024.csv

Usage (from CarpetaDeTrabajo, about 1 minute):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\check_east_group_years_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.results import load_stl_cube  # noqa: E402

# ---------------- settings ----------------
SOIL_MOISTURE = {
    "era5": (config.MONTHLY_DIR / "era5_monthly_1991_2024.nc", "swvl1"),
    "cci": (config.MONTHLY_DIR / "cci_monthly_1991_2024.nc", "sm"),
}
RAIN_FILE = config.CLIMATE_PROCESSED / "eobs_rr_monthly_1991_2024.nc"
OUTPUT_TABLE = config.CLIMATE_PROCESSED / "east_group_hydrological_years_1992_2024.csv"
FIRST_HYDROLOGICAL_YEAR = 1992                  # October 1991 - September 1992
LAST_HYDROLOGICAL_YEAR = 2024                   # October 2023 - September 2024
FIRST_RECENT_YEAR = 2014                        # 2013/14
EAST = 2                                        # Ward groups by size: 0 north and west, 1 south-west, 2 east
N_CLUSTERS = 3
CLUSTER_WINDOW_YEARS = 1


def year_label(year):
    """Hydrological year ending in `year` as text, e.g. 2014 -> '2013/14'."""
    return f"{year - 1}/{year % 100:02d}"


def hydrological_year_values(cube, times, years, use_sum):
    """
    Value of each hydrological year for each pixel: the total (monthly mean x days of the month) if
    use_sum, otherwise the mean of the 12 months. cube has dimensions (time, lat, lon).
    """
    hydrological_year = np.where(times.month >= 10, times.year + 1, times.year)
    days = times.days_in_month.values.astype("float64")
    result = np.full((len(years),) + cube.shape[1:], np.nan)
    for i in range(len(years)):
        rows = hydrological_year == years[i]
        if rows.sum() != 12:
            raise ValueError(f"hydrological year {years[i]} does not have 12 months")
        if use_sum:
            result[i] = (cube[rows] * days[rows][:, None, None]).sum(axis=0)
        else:
            result[i] = cube[rows].mean(axis=0)
    return result


if OUTPUT_TABLE.exists():
    raise FileExistsError(f"{OUTPUT_TABLE} already exists; move or delete it first")

years = np.arange(FIRST_HYDROLOGICAL_YEAR, LAST_HYDROLOGICAL_YEAR + 1)
recent = years >= FIRST_RECENT_YEAR
mask = load_mask()

# ---------------- 1. Precipitation and soil moisture by hydrological year ----------------
rain = apply_mask(xr.open_dataset(RAIN_FILE)["rr"].astype("float64").load(), mask)
times = pd.DatetimeIndex(rain["time"].values)
rain_years = hydrological_year_values(rain.values, times, years, use_sum=True)
rain_complete = np.isfinite(rain.values).all(axis=0)

soil_years = {}
for product in SOIL_MOISTURE:
    path, variable = SOIL_MOISTURE[product]
    soil = apply_mask(xr.open_dataset(path)[variable].astype("float64").load(), mask)
    if not (pd.DatetimeIndex(soil["time"].values) == times).all():
        raise ValueError(f"{product}: soil moisture and rain do not have the same months")
    soil_years[product] = hydrological_year_values(soil.values, times, years, use_sum=False)

# ---------------- 2. Ward groups of 1991-2024 of each product ----------------
group_maps = {}
for product in SOIL_MOISTURE:
    path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{CLUSTER_WINDOW_YEARS}y.nc"
    curves, valid = pixel_curves(load_stl_cube(str(path))["trend"])
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), N_CLUSTERS))
    group_maps[product] = values_to_map(labels, valid)

# ---------------- 3. Eastern group: anomalies, summary and table ----------------
table = pd.DataFrame({"hydrological_year": [year_label(y) for y in years], "year_end": years})
for group_product in SOIL_MOISTURE:
    in_group = group_maps[group_product] == EAST
    with_rain = in_group & rain_complete
    print(f"\n=== eastern group of {group_product}: {in_group.sum()} pixels ({with_rain.sum()} with E-OBS)")
    rain_total = rain_years[:, with_rain].mean(axis=1)
    table[f"rain_mm_{group_product}_groups"] = rain_total.round(1)
    print(f"rain: mean before {year_label(FIRST_RECENT_YEAR)} {rain_total[~recent].mean():.0f} mm, "
          f"since {rain_total[recent].mean():.0f} mm; wettest since: "
          f"{year_label(years[recent][rain_total[recent].argmax()])} {rain_total[recent].max():.0f} mm; "
          f"rank among the {len(years)} years: {int((rain_total >= rain_total[recent].max()).sum())}")
    for soil_product in SOIL_MOISTURE:
        values = soil_years[soil_product][:, in_group].mean(axis=1)
        if not np.isfinite(values).all():
            raise ValueError(f"{soil_product}: missing soil moisture in the group")
        if values.min() < 0 or values.max() > 0.6:
            raise ValueError(f"{soil_product}: soil moisture outside 0-0.6 m3/m3")
        anomaly = values - values.mean()
        table[f"{soil_product}_anomaly_{group_product}_groups"] = anomaly.round(4)
        print(f"{soil_product}: years below the mean since {year_label(FIRST_RECENT_YEAR)}: "
              f"{int((anomaly[recent] < 0).sum())} of {int(recent.sum())}; wettest year before "
              f"{anomaly[~recent].max():+.4f}, since {anomaly[recent].max():+.4f} m3/m3")
    wettest = years[recent][rain_total[recent].argmax()]
    row = years == wettest
    print(f"in {year_label(wettest)}: ERA5-Land {table.loc[row, f'era5_anomaly_{group_product}_groups'].item():+.4f}, "
          f"CCI {table.loc[row, f'cci_anomaly_{group_product}_groups'].item():+.4f} m3/m3")

table.to_csv(OUTPUT_TABLE, index=False)
print(f"\nsaved {OUTPUT_TABLE} ({len(table)} rows)")
