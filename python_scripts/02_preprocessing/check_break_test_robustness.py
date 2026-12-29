"""
Three checks on the break test of CCI against ERA5-Land (run_break_test_cci_vs_era5.py), decided on
21-dec-2026. Question: is the separation of the two products since 2014 due to breaks in CCI?

Check 1, pixels without breaks. The separation of a pixel is the mean of the difference of standardized
anomalies (CCI minus ERA5-Land) in 2014-2024 minus its mean in 1996-2013. If the breaks caused it, it should
disappear in the pixels where the test finds no break (level or spread) at any of the 13 dates.
A date that could not be tested in a pixel counts as "no break found".

Check 2, sensitivity of the group test. "No break" only means something if the test could have seen a step as
large as the separation. For each Ward group:
  - size of the separation in CCI units (m3/m3): monthly anomalies of the group means, CCI minus the
    ERA5-Land anomalies rescaled with a least-squares line, 2014-2024 minus 1996-2013;
  - smallest drop that the test would detect at the dates around 2014 (preprocessing/homogeneity.py,
    smallest_detected_drop), in steps of 0.0005 m3/m3;
  - the same test at March 2014 (arrival of GPM), a date left out of the 13 because it is too close to its
    neighbours. The periods of 12, 24 and 60 months on each side cross other sensor changes, so this is only
    indicative.

Check 3, drying of CCI itself without the pixels with breaks (any of the 13 dates), in m3/m3:
  - change of the mean, 2014-2024 minus 1991-2013 (as 05_stl/plot_mean_difference_1991_2024.py);
  - Theil-Sen slope per decade of the 5-year STL trend of 2010-2024 (as in Section 4.2), median of the pixels.
  By Ward group of 1991-2024 and by the regions of Section 4.2 (climate/regions.py; needs the Natural Earth
  units of 08_climate/01_download/download_admin_regions.py). ERA5-Land is given for the same pixels.

Our choices: the start in 1996 (before, CCI has few satellites and hardly shows the drought of the early 1990s)
and the cut in 2014 (chosen by looking at the data). The p-values are not corrected for autocorrelation.

Output (new tables, nothing else is written):
    Data\\SM\\processed\\homogeneity\\check_separation_pixels_without_breaks.csv
    Data\\SM\\processed\\homogeneity\\check_group_test_sensitivity.csv
    Data\\SM\\processed\\homogeneity\\check_drying_pixels_without_breaks.csv

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\check_break_test_robustness.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from preprocessing.homogeneity import (period_masks, relative_break_test,  # noqa: E402
                                       smallest_detected_drop, standardized_anomalies)
from stl_tools.data import load_mask  # noqa: E402
from stl_tools.results import load_stl_cube  # noqa: E402
from stl_tools.slopes import slope_map  # noqa: E402

# ---------------- settings ----------------
HOMOGENEITY_DIR = config.MONTHLY_DIR.parents[1] / "homogeneity"
PIXEL_RESULTS = HOMOGENEITY_DIR / "break_test_cci_vs_era5_1991_2024_pixels_clusters1991_2024.nc"
PIXEL_TABLE = HOMOGENEITY_DIR / "check_separation_pixels_without_breaks.csv"
SENSITIVITY_TABLE = HOMOGENEITY_DIR / "check_group_test_sensitivity.csv"
DRYING_TABLE = HOMOGENEITY_DIR / "check_drying_pixels_without_breaks.csv"
EARLY_YEARS = (1996, 2013)
LATE_YEARS = (2014, 2024)
GROUP_NAMES = ["north and west", "south-west", "east"]     # Ward groups 1, 2, 3 (by size)
# Tested dates around 2014, each with the kept date before and after it
TESTED_DATES = [("2010-11", "2012-07", "2013-09"), ("2012-07", "2013-09", "2015-04"),
                ("2013-09", "2015-04", "2019-01")]
GPM_PERIODS = [("2013-03", "2014-03", "2015-03"), ("2012-03", "2014-03", "2016-03"),
               ("2009-03", "2014-03", "2019-03")]          # 12, 24 and 60 months on each side
STEPS = np.arange(1, 81) * 0.0005                           # drops tried, m3/m3
MIN_MONTHS = 12                                             # test settings as in run_break_test_cci_vs_era5.py
MIN_SPEARMAN = 0.5
MAX_SPEARMAN_P = 0.05
ALPHA = 0.01

# ---------------- 1. Data ----------------
mask = load_mask().values.astype(bool)
cci_file = xr.open_dataset(config.MONTHLY_DIR / "cci_monthly_1991_2024.nc")
era5_file = xr.open_dataset(config.MONTHLY_DIR / "era5_monthly_1991_2024.nc")
times = pd.DatetimeIndex(cci_file["time"].values)
era5_times = pd.DatetimeIndex(era5_file["time"].values)
if not times.to_period("M").equals(era5_times.to_period("M")):
    raise ValueError("the two products do not have the same months")
cci = cci_file["sm"].values.astype("float64")
era5 = era5_file["swvl1"].values.astype("float64")
years = times.year.values
months = times.month.values
early = (years >= EARLY_YEARS[0]) & (years <= EARLY_YEARS[1])
late = (years >= LATE_YEARS[0]) & (years <= LATE_YEARS[1])

# Ward groups of 1991-2024 (1-year window), as in Section 4.5
group_maps = {}
for product in ["era5", "cci"]:
    stl_path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_1y.nc"
    curves, valid = pixel_curves(load_stl_cube(str(stl_path))["trend"])
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), 3))
    group_maps[product] = values_to_map(labels, valid)

# ---------------- 2. Check 1: separation in the pixels without breaks ----------------
result_class = xr.open_dataset(PIXEL_RESULTS)["result_class"].values     # (date, lat, lon); 2, 3, 4 = break
has_break = (result_class >= 2).any(axis=0)
not_tested = ((result_class == 0).any(axis=0) & mask)
print(f"pixels without any break: {(mask & ~has_break).sum()} of {mask.sum()} "
      f"({(not_tested & ~has_break).sum()} of them with some date not tested)")

# Standardized anomalies of the pixels of the mask: (month, pixel)
difference = (standardized_anomalies(cci[:, mask], months) - standardized_anomalies(era5[:, mask], months))
separation = np.full(mask.shape, np.nan)
separation[mask] = difference[late].mean(axis=0) - difference[early].mean(axis=0)

rows = []
for product in group_maps:
    for g in range(3):
        in_group = group_maps[product] == g
        rows.append({
            "groups_of": product, "group": GROUP_NAMES[g],
            "n_all": int(in_group.sum()), "separation_all": separation[in_group].mean(),
            "n_without_breaks": int((in_group & ~has_break).sum()),
            "separation_without_breaks": separation[in_group & ~has_break].mean(),
            "n_with_breaks": int((in_group & has_break).sum()),
            "separation_with_breaks": separation[in_group & has_break].mean(),
        })
pixel_table = pd.DataFrame(rows)
print("\nCheck 1: separation (standard deviations), 2014-2024 minus 1996-2013")
print(pixel_table.round(2).to_string(index=False))

# ---------------- 3. Check 2: sensitivity of the group test ----------------
rows = []
for product in group_maps:
    for g in range(3):
        in_group = group_maps[product] == g
        cci_mean = cci[:, in_group].mean(axis=1)
        era5_mean = era5[:, in_group].mean(axis=1)

        # Size of the separation in CCI units
        cci_anomaly = cci_mean.copy()
        era5_anomaly = era5_mean.copy()
        for month in range(1, 13):
            this_month = months == month
            cci_anomaly[this_month] -= cci_mean[this_month].mean()
            era5_anomaly[this_month] -= era5_mean[this_month].mean()
        slope = np.polyfit(era5_anomaly, cci_anomaly, 1)[0]
        scaled_difference = cci_anomaly - slope * era5_anomaly
        group_separation = scaled_difference[late].mean() - scaled_difference[early].mean()

        for previous_date, date, next_date in TESTED_DATES + GPM_PERIODS:
            before, after = period_masks(times, previous_date, date, next_date)
            result = relative_break_test(cci_mean, era5_mean, before, after, MIN_MONTHS, MIN_SPEARMAN,
                                         MAX_SPEARMAN_P, ALPHA)
            smallest = smallest_detected_drop(cci_mean, era5_mean, before, after, STEPS, MIN_MONTHS,
                                              MIN_SPEARMAN, MAX_SPEARMAN_P, ALPHA)
            rows.append({
                "groups_of": product, "group": GROUP_NAMES[g], "date": date,
                "n_before": result["n_before"], "n_after": result["n_after"],
                "separation": group_separation, "level_change": result["level_change"],
                "wilcoxon_p": result["wilcoxon_p"], "smallest_detected_drop": smallest,
            })
sensitivity_table = pd.DataFrame(rows)
to_print = sensitivity_table.copy()
for column in ["separation", "level_change", "smallest_detected_drop"]:
    to_print[column] = (1000 * to_print[column]).round(1)
print("\nCheck 2: separation, observed step and smallest detected drop (1e-3 m3/m3)")
print(to_print.round(3).to_string(index=False))

# ---------------- 4. Check 3: drying of CCI without the pixels with breaks ----------------
areas = {}
for product in group_maps:
    for g in range(3):
        areas[f"{GROUP_NAMES[g]} (Ward, {product})"] = group_maps[product] == g
lat = cci_file["lat"].values
lon = cci_file["lon"].values
regions = region_masks(lat, lon, mask, nearest_unit_names(lat, lon, mask, read_admin_units(MASK_COUNTRIES)))
areas["south (Section 4.2)"] = regions["south"]
areas["north (Section 4.2)"] = regions["north"]

series = {"cci": cci, "era5": era5}
rows = []
for product in series:
    change = series[product][late].mean(axis=0) - series[product][years < LATE_YEARS[0]].mean(axis=0)
    stl_path = config.STL_RESULTS_DIR / f"{product}_monthly_stl_5y.nc"
    slopes = slope_map(load_stl_cube(str(stl_path))["trend"], "theilsen").values
    for name in areas:
        everything = areas[name]
        without = areas[name] & ~has_break
        rows.append({
            "product": product, "area": name, "n_all": int(everything.sum()), "n_without": int(without.sum()),
            "change_all": change[everything].mean(), "change_without": change[without].mean(),
            "slope_all": np.median(slopes[everything]), "slope_without": np.median(slopes[without]),
            "negative_slope_all": 100 * np.mean(slopes[everything] < 0),
            "negative_slope_without": 100 * np.mean(slopes[without] < 0),
        })
drying_table = pd.DataFrame(rows)
to_print = drying_table.copy()
for column in ["change_all", "change_without", "slope_all", "slope_without"]:
    to_print[column] = 1000 * to_print[column]
print("\nCheck 3: change since 2014 and slope of 2010-2024 per decade (1e-3 m3/m3), % of pixels with negative slope")
print(to_print.round(1).to_string(index=False))

# ---------------- 5. Save ----------------
drying_table.to_csv(DRYING_TABLE, index=False)
print("\nsaved:", DRYING_TABLE)
pixel_table.to_csv(PIXEL_TABLE, index=False)
sensitivity_table.to_csv(SENSITIVITY_TABLE, index=False)
print("saved:", PIXEL_TABLE)
print("saved:", SENSITIVITY_TABLE)
