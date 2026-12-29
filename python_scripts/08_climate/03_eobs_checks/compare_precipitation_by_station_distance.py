"""
Does E-OBS precipitation drift away from ERA5-Land where (and when) the rain gauges are far away?

ERA5-Land precipitation comes from the model, so it does not depend on the station network: if E-OBS
moves away from ERA5-Land exactly in the pixels far from any station, and exactly in the years when
they are far, the change comes from the network and not from the climate. ERA5-Land is not the truth;
only changes of the agreement matter here, not its level (E-OBS already gives less rain than ERA5-Land
in the interior of Spain, where there are many stations).

Distance: to the nearest rain gauge (rr) of the E-OBS v34.0e station list active in each year
(climate/stations.py; same choices as plot_station_distance.py). Classes (decided on 9-nov-2026): near < 40 km, far 40-60 km, very far >= 60 km.

Three checks:
  1. Groups by the WORST year (largest distance 2011-2024): Spain (all near), Portugal near, far and
     very far. Regional mean of the annual ratio E-OBS / ERA5-Land, 2010-2024.
  2. Pixel by pixel and year by year (Portugal): change of the annual ratio with respect to the same
     pixel in 2010 (when almost every pixel was near), grouped by the distance IN THAT YEAR. This
     removes the own level of each place and shows whether the ratio changes when a pixel becomes far.
  3. Correlation of the monthly anomalies (each product minus its own monthly climatology, as `anom`)
     2011-2024, Pearson and Spearman (ranks), maps and correlation against the mean distance.

Pixels: those of the Iberia mask with data in both products (981; E-OBS has no data in 19 coastal
pixels).

Output (only figures; numbers are printed):
    figures\\climate\\precipitation\\by_station_distance_ratio_groups.png
    figures\\climate\\precipitation\\by_station_distance_ratio_change.png
    figures\\climate\\precipitation\\by_station_distance_correlation.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\03_eobs_checks\\compare_precipitation_by_station_distance.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_eobs_checks  # noqa: E402
from climate.precipitation import (annual_totals, common_pixels, correlation_maps,  # noqa: E402
                                   monthly_anomalies, monthly_totals_from_daily)
from climate.stations import distance_by_year, distance_class, read_station_list  # noqa: E402

# ---------------- settings ----------------
EOBS_PATH = config.CLIMATE_PROCESSED / "eobs_rr_daily_2010_2024.nc"
ERA5_PATH = config.CLIMATE_PROCESSED / "era5land_tp_monthly_2010_2024.nc"
STATION_LIST = config.RAW_EOBS_DIR / "stations_info_rr_v34.0e.txt"
STATION_BOX = (33.0, 47.0, -13.0, 8.0)   # as in plot_station_distance.py
YEARS = list(range(2010, 2025))
CLASS_EDGES_KM = [40.0, 60.0]
CLASS_NAMES = ["near (< 40 km)", "far (40-60 km)", "very far (>= 60 km)"]
REFERENCE_YEAR = 2010                     # check 2: change with respect to this year
CORRELATION_START = "2011-01-01"          # check 3: period after the network change
OUT_DIR = config.FIGURES_DIR / "climate" / "precipitation"

# ---------------- 1. Data, pixels and distances ----------------
eobs_monthly = monthly_totals_from_daily(xr.open_dataset(EOBS_PATH)["rr"])
era5_monthly = xr.open_dataset(ERA5_PATH)["tp"]
assert np.array_equal(eobs_monthly["time"].values, era5_monthly["time"].values)
eobs_annual = annual_totals(eobs_monthly)
era5_annual = annual_totals(era5_monthly)
ratio = (eobs_annual / era5_annual).values           # (year, lat, lon)

mask_file = xr.open_dataset(config.IBERIA_MASK)
lat = mask_file["lat"].values
lon = mask_file["lon"].values
country = mask_file["country"].values
compared = (mask_file["iberia_mask"].values == 1) & common_pixels([eobs_monthly, era5_monthly])
spain = compared & (country == "Spain")
portugal = compared & (country == "Portugal")
print(f"pixels compared: {int(compared.sum())} (Spain {int(spain.sum())}, Portugal {int(portugal.sum())})")

lat_min, lat_max, lon_min, lon_max = STATION_BOX
stations = read_station_list(STATION_LIST, lat_min, lat_max, lon_min, lon_max)
distances = distance_by_year(lat, lon, stations, YEARS)
worst_distance = np.max(np.stack([distances[year] for year in YEARS if year > REFERENCE_YEAR]), axis=0)
worst_class = distance_class(worst_distance, CLASS_EDGES_KM)
assert np.all(worst_class[spain] == 0), "a Spanish pixel is far from every station"

# ---------------- 2. Check 1: ratio by group (worst year) ----------------
groups = {"Spain": spain}
for k in range(len(CLASS_NAMES)):
    groups[f"Portugal, {CLASS_NAMES[k]}"] = portugal & (worst_class == k)

ratio_by_group = {}
print("\nCheck 1: mean annual ratio E-OBS / ERA5-Land by group (groups by the worst year 2011-2024)")
header = "  year"
for name in groups:
    header = header + f" | {name} ({int(groups[name].sum())})"
print(header)
for name in groups:
    ratio_by_group[name] = []
    for y in range(len(YEARS)):
        ratio_by_group[name].append(np.mean(ratio[y][groups[name]]))
for y in range(len(YEARS)):
    line = f"  {YEARS[y]}"
    for name in groups:
        line = line + f" | {ratio_by_group[name][y]:.3f}"
    print(line)

# ---------------- 3. Check 2: change since 2010 by the distance in that year (Portugal) ----------------
reference_index = YEARS.index(REFERENCE_YEAR)
values_by_class = []
for k in range(len(CLASS_NAMES)):
    values_by_class.append([])
for y in range(len(YEARS)):
    if YEARS[y] == REFERENCE_YEAR:
        continue
    classes_this_year = distance_class(distances[YEARS[y]], CLASS_EDGES_KM)
    change = ratio[y] - ratio[reference_index]
    for k in range(len(CLASS_NAMES)):
        selected = portugal & (classes_this_year == k)
        values_by_class[k].extend(change[selected].tolist())

print(f"\nCheck 2 (Portugal, pixel-years {YEARS[1]}-{YEARS[-1]}): ratio in the year - ratio in {REFERENCE_YEAR}")
for k in range(len(CLASS_NAMES)):
    values = np.array(values_by_class[k])
    print(f"  {CLASS_NAMES[k]:22s} n = {len(values):4d}  median {np.median(values):+.3f}  "
          f"25-75 % [{np.percentile(values, 25):+.3f}, {np.percentile(values, 75):+.3f}]")

# ---------------- 4. Check 3: correlation of the monthly anomalies ----------------
eobs_anomalies = monthly_anomalies(eobs_monthly).sel(time=slice(CORRELATION_START, None))
era5_anomalies = monthly_anomalies(era5_monthly).sel(time=slice(CORRELATION_START, None))
pearson, spearman = correlation_maps(eobs_anomalies, era5_anomalies)
pearson = np.where(compared, pearson, np.nan)
spearman = np.where(compared, spearman, np.nan)
mean_distance = np.mean(np.stack([distances[year] for year in YEARS if year > REFERENCE_YEAR]), axis=0)

print(f"\nCheck 3: correlation of the monthly anomalies {CORRELATION_START[:4]}-{YEARS[-1]}, median by group")
for name in groups:
    print(f"  {name:32s} Pearson {np.nanmedian(pearson[groups[name]]):.2f}  "
          f"Spearman {np.nanmedian(spearman[groups[name]]):.2f}")

# ---------------- 5. Figures ----------------
title = "E-OBS v34.0e vs ERA5-Land precipitation, by distance to the nearest E-OBS rain gauge"
print("\nsaved:", plots_eobs_checks.plot_ratio_by_group(YEARS, ratio_by_group, title,
                                          str(OUT_DIR / "by_station_distance_ratio_groups.png"),
                                          show_title=False))   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
values_as_arrays = []
for k in range(len(CLASS_NAMES)):
    values_as_arrays.append(np.array(values_by_class[k]))
print("saved:", plots_eobs_checks.plot_ratio_change_by_distance(CLASS_NAMES, values_as_arrays, f"{title} (Portugal)",
                                                   str(OUT_DIR / "by_station_distance_ratio_change.png")))
print("saved:", plots_eobs_checks.plot_correlation_maps(lat, lon, pearson, spearman, mean_distance, portugal,
                                           f"{title}: monthly anomalies {CORRELATION_START[:4]}-{YEARS[-1]}",
                                           str(OUT_DIR / "by_station_distance_correlation.png")))
