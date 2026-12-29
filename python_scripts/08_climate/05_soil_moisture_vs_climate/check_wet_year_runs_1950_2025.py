"""
How unusual is the lack of wet years in the south-west since 2013/14? E-OBS precipitation of the
south-western Ward group, by hydrological year (October-September), from 1950/51 to 2024/25.

Question (28-dec-2026): since 2013/14 even the wettest year of the south-western group is only a
little above the mean. How long is the longest earlier run of consecutive years in which no year reached
that amount?

Choices (decided on 28-dec-2026):
  - Threshold = the largest hydrological-year total of 2013/14-2023/24 (the years of the soil moisture
    series since 2014): 542 mm with the groups of ERA5-Land. A run is a sequence of consecutive years whose
    totals are all at or below the threshold.
  - Group: south-western Ward group of 1991-2024 (STL trend, 1-year window), as in Sections 4.5 and 4.6.
    Main result with the groups of ERA5-Land; the groups of CCI are printed as a check.
  - Rain: E-OBS v34.0e ensemble mean, whole record (1950-01 to 2026-06), so the hydrological years
    1950/51 to 2024/25. 2024/25 is after the end of the soil moisture series and is shown separately.
  - Group value: simple mean of the pixels of the group (all of them have data in every month).
    Also without the 56 pixels far from the rain gauges (eobs_far_from_stations_mask.nc).
  - The station network is much sparser before 1990: the number of active stations inside the group is
    printed to read the early years with care.

Output (new table, nothing else is written):
    Data\\climate\\processed\\eobs_rr_hydrological_years_southwest_1951_2025.csv

Usage (from CarpetaDeTrabajo, about 30 seconds):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\check_wet_year_runs_1950_2025.py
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
from stl_tools.results import load_stl_cube  # noqa: E402

# ---------------- settings ----------------
RAIN_FILE = config.RAW_EOBS_DIR / "rr_ens_mean_0.25deg_reg_v34.0e.nc"
STATIONS_FILE = config.RAW_EOBS_DIR / "stations_info_rr_v34.0e.txt"
FAR_MASK_FILE = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUTPUT_TABLE = config.CLIMATE_PROCESSED / "eobs_rr_hydrological_years_southwest_1951_2025.csv"
FIRST_YEAR, LAST_YEAR = 1950, 2026              # calendar years read from E-OBS
FIRST_HYDROLOGICAL_YEAR = 1951                  # October 1950 - September 1951
LAST_HYDROLOGICAL_YEAR = 2025                   # October 2024 - September 2025
THRESHOLD_YEARS = (2014, 2024)                  # hydrological years 2013/14 to 2023/24
SOUTH_WEST = 1                                  # Ward groups by size: 0 north and west, 1 south-west, 2 east
N_CLUSTERS = 3


def year_label(year):
    """Hydrological year ending in `year` as text, e.g. 2014 -> '2013/14'."""
    return f"{year - 1}/{year % 100:02d}"


def longest_runs(years, totals, threshold, n_runs):
    """
    Runs of consecutive years whose totals are all <= threshold, longest first.
    Returns a list of (first year, last year, length).
    """
    runs = []
    start = None
    for i in range(len(years)):
        below = totals[i] <= threshold
        if below and start is None:
            start = years[i]
        if not below and start is not None:
            runs.append((start, years[i - 1], years[i - 1] - start + 1))
            start = None
    if start is not None:
        runs.append((start, years[-1], years[-1] - start + 1))
    runs.sort(key=lambda run: run[2], reverse=True)
    return runs[:n_runs]


# ---------------- 1. Ward groups of 1991-2024 (1-year window) of both products ----------------
group_maps = {}
grid_lat = None
grid_lon = None
for product in ["era5", "cci"]:
    trend = load_stl_cube(str(config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_1y.nc"))["trend"]
    curves, valid = pixel_curves(trend)
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), N_CLUSTERS))
    group_maps[product] = values_to_map(labels, valid)
    grid_lat = trend["lat"].values
    grid_lon = trend["lon"].values
    print(f"{product}: south-western group with {(group_maps[product] == SOUTH_WEST).sum()} pixels")
far_map = xr.open_dataset(FAR_MASK_FILE)["far_from_stations"].values.astype(bool)

# ---------------- 2. Monthly rain totals of E-OBS on the analysis grid, read year by year ----------------
# The file stores one map of Europe per day, so it is read one calendar year at a time.
rain_file = xr.open_dataset(RAIN_FILE)
rain = rain_file["rr"].sel(latitude=slice(grid_lat.min(), grid_lat.max()),
                           longitude=slice(grid_lon.min(), grid_lon.max()))
# E-OBS has ascending latitude; put it in the order of the soil moisture grid (descending)
rain = rain.sel(latitude=grid_lat, longitude=grid_lon, method="nearest", tolerance=0.01)
monthly_totals = []
monthly_complete = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    one_year = rain.sel(time=str(year)).load()
    monthly_totals.append(one_year.resample(time="MS").sum(min_count=1))
    days_with_data = one_year.notnull().resample(time="MS").sum()
    days_in_month = pd.DatetimeIndex(days_with_data["time"].values).days_in_month.values
    monthly_complete.append(days_with_data == days_in_month[:, None, None])
monthly_totals = xr.concat(monthly_totals, dim="time")
monthly_complete = xr.concat(monthly_complete, dim="time")
times = pd.DatetimeIndex(monthly_totals["time"].values)
hydrological_year = times.year.values + (times.month.values >= 10)
years = np.arange(FIRST_HYDROLOGICAL_YEAR, LAST_HYDROLOGICAL_YEAR + 1)

# ---------------- 3. Hydrological-year totals of the south-western group ----------------
table = pd.DataFrame({"hydrological_year": [year_label(y) for y in years], "year_end": years})
cases = [("era5_groups", group_maps["era5"] == SOUTH_WEST),
         ("era5_groups_without_far_pixels", (group_maps["era5"] == SOUTH_WEST) & ~far_map),
         ("cci_groups", group_maps["cci"] == SOUTH_WEST)]
for name, in_group in cases:
    values = monthly_totals.values[:, in_group]
    complete = monthly_complete.values[:, in_group]
    if np.isnan(values).any() or not complete.all():
        raise ValueError(f"{name}: some pixel has a month with missing days")
    group_series = values.mean(axis=1)
    totals = []
    for year in years:
        rows = hydrological_year == year
        if rows.sum() != 12:
            raise ValueError(f"hydrological year {year} does not have 12 months")
        totals.append(group_series[rows].sum())
    table[name + "_mm"] = np.round(totals, 1)

# ---------------- 4. Threshold and runs ----------------
for name, in_group in cases:
    totals = table[name + "_mm"].values
    recent = (years >= THRESHOLD_YEARS[0]) & (years <= THRESHOLD_YEARS[1])
    threshold = totals[recent].max()
    wettest_recent = years[recent][np.argmax(totals[recent])]
    print(f"\n=== {name}: {in_group.sum()} pixels")
    print(f"mean 1950/51-2024/25: {totals.mean():.0f} mm (standard deviation {totals.std(ddof=1):.0f})")
    print(f"threshold: wettest year of {year_label(THRESHOLD_YEARS[0])}-{year_label(THRESHOLD_YEARS[1])} = "
          f"{year_label(wettest_recent)}, {threshold:.0f} mm ({100 * (threshold / totals.mean() - 1):+.0f} % "
          f"of the mean); 2024/25: {totals[-1]:.0f} mm")
    before = years < THRESHOLD_YEARS[0]
    print(f"years above the threshold before {year_label(THRESHOLD_YEARS[0])}: "
          f"{(totals[before] > threshold).sum()} of {before.sum()}")
    up_to_2024 = years <= THRESHOLD_YEARS[1]
    for first, last, length in longest_runs(years[up_to_2024], totals[up_to_2024], threshold, 4):
        print(f"   run {year_label(first)} - {year_label(last)}: {length} years")
    # how close the run of the 1980s comes: years of 1979/80-1988/89 above the threshold
    eighties = (years >= 1980) & (years <= 1989)
    print("   1979/80-1988/89 above the threshold:",
          [f"{year_label(y)} {t:.0f} mm" for y, t in zip(years[eighties], totals[eighties]) if t > threshold])
    print(f"   mean 1979/80-1994/95: {totals[(years >= 1980) & (years <= 1995)].mean():.0f} mm; "
          f"mean 2013/14-2023/24: {totals[recent].mean():.0f} mm")

# ---------------- 5. Stations of the E-OBS network inside the south-western group (ERA5-Land groups) ----------------
stations = pd.read_csv(STATIONS_FILE, sep="|", skipinitialspace=True)
stations.columns = [column.strip().lstrip("#") for column in stations.columns]
start = pd.to_datetime(stations["START"].str.strip()).dt.year.values
stop = pd.to_datetime(stations["STOP"].str.strip()).dt.year.values
in_group_cell = np.zeros(len(stations), dtype=bool)
for k in range(len(stations)):
    i = int(np.argmin(np.abs(grid_lat - stations["LAT"].values[k])))
    j = int(np.argmin(np.abs(grid_lon - stations["LON"].values[k])))
    inside_cell = (abs(grid_lat[i] - stations["LAT"].values[k]) <= 0.125
                   and abs(grid_lon[j] - stations["LON"].values[k]) <= 0.125)
    in_group_cell[k] = inside_cell and group_maps["era5"][i, j] == SOUTH_WEST
print("\nactive precipitation stations inside the south-western group (counted if their period overlaps the year):")
for year in [1951, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2025]:
    active = in_group_cell & (start <= year) & (stop >= year)
    print(f"   {year}: {active.sum()}")

# ---------------- 6. Save and check ----------------
if OUTPUT_TABLE.exists():
    raise FileExistsError(f"{OUTPUT_TABLE} already exists; delete it first if it should be recomputed")
table.to_csv(OUTPUT_TABLE, index=False)
print(f"\n{len(table)} hydrological years saved to {OUTPUT_TABLE}")
