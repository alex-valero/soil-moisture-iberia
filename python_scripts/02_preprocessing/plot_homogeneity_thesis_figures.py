"""
Figures of the thesis for the reliability of the two products (Section 4.6), made from the results that are
already saved (17-dec-2026):
  1. Difference between CCI GAPFILLED and ERA5-Land, 1991-2024: yearly mean (calendar years) of the
     difference of their standardized anomalies (as zanom: calendar-month mean of 1991-2024 removed, divided by
     one standard deviation per pixel), averaged over each Ward group of 1991-2024 (1-year window). One panel
     per group; two lines, with the groups of ERA5-Land and with those of CCI (the groups are paired by their
     number, as in Section 4.5). Vertical lines: the 13 dates of the break test (verified sensor changes of
     CCI v9.1, preprocessing/homogeneity.py), not the approximate dates of check_cci_vs_era5_1991_2024.py.
  2. Break test by Ward group (table only; the groups are shown in Section 4.5): the mean of all the pixels of
     each group; the version without the 81 CCI pixels without observations is in the CSV and in the text.
  3. Break test per pixel: result at each tested date.
The script also prints the yearly differences and the CCI observed fraction by group and period, and the
percentage of tested pixels with a level break in each group (both clusterings), with how many are negative and
positive.

Inputs: monthly CCI and ERA5-Land 1991-2024, their 1-year STL of 1991-2024 (for the groups) and the results of
run_break_test_cci_vs_era5.py with CLUSTER_PERIOD = "1991-2024" (suffix _clusters1991_2024). Nothing is saved
in Data/.

Output:
    figures\\stl\\03_long_series\\thesis_cci_minus_era5_by_ward_group_1991_2024.png
    figures\\stl\\03_long_series\\break_test\\clusters_1991_2024\\thesis_break_test_by_cluster.png
    figures\\stl\\03_long_series\\break_test\\clusters_1991_2024\\thesis_break_test_pixel_results.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\plot_homogeneity_thesis_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.plots import THESIS_WARD_COLORS  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from preprocessing import break_test_plots  # noqa: E402
from preprocessing.homogeneity import CCI_V091_SENSOR_CHANGES, merge_short_periods, standardized_anomalies  # noqa: E402
from stl_tools.data import load_mask  # noqa: E402
from stl_tools.results import load_stl_cube  # noqa: E402

# ---------------- settings ----------------
SERIES_START = "1991-01"
SERIES_END = "2025-01"
MIN_MONTHS = 12                 # the same as run_break_test_cci_vs_era5.py (it fixes the 13 tested dates)
CLUSTER_WINDOW_YEARS = 1
N_CLUSTERS = 3
PRODUCT_NAMES = {"era5": "ERA5-Land", "cci": "CCI"}
GROUP_NAMES = ["north and west", "south-west", "east"]   # groups numbered by size, paired between products
PERIODS = [(1991, 1995), (1996, 2013), (2014, 2024), (2020, 2024)]   # only for the printed summary
RESULT_SUFFIX = "_clusters1991_2024"
DIFFERENCE_PATH = config.FIGURES_DIR / "stl" / "03_long_series" / "thesis_cci_minus_era5_by_ward_group_1991_2024.png"
BREAK_FIGURE_DIR = config.FIGURES_DIR / "stl" / "03_long_series" / "break_test" / "clusters_1991_2024"
FLAGGED_LABEL = "CCI pixel without observations (2010-2024)"

# ---------------- 1. Read both products, 1991-2024 ----------------
mask = load_mask()
pixels = mask.values
cci_file = xr.open_dataset(config.MONTHLY_DIR / "cci_monthly_1991_2024.nc")
era5_file = xr.open_dataset(config.MONTHLY_DIR / "era5_monthly_1991_2024.nc")
times = pd.DatetimeIndex(cci_file["time"].values)
if not (pd.DatetimeIndex(era5_file["time"].values) == times).all():
    raise ValueError("the two products do not have the same months")
years = times.year.values
cci_values = cci_file["sm"].values.astype("float64")[:, pixels]
era5_values = era5_file["swvl1"].values.astype("float64")[:, pixels]
observed = cci_file["gapmask"].values.astype("float64")[:, pixels]
lat = mask["lat"].values
lon = mask["lon"].values

# ---------------- 2. Ward groups of 1991-2024 (1-year window), as in Section 4.5 ----------------
group_maps = {}
for product in PRODUCT_NAMES:
    trend = load_stl_cube(str(config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{CLUSTER_WINDOW_YEARS}y.nc"))["trend"]
    curves, valid = pixel_curves(trend)
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), N_CLUSTERS))
    group_maps[product] = values_to_map(labels, valid)
    print(f"{PRODUCT_NAMES[product]} groups: sizes {np.bincount(labels).tolist()}")

# ---------------- 3. The 13 tested dates ----------------
change_dates = []
for date, name in CCI_V091_SENSOR_CHANGES:
    change_dates.append(date)
kept, dropped = merge_short_periods(SERIES_START, SERIES_END, change_dates, MIN_MONTHS)
print(f"tested dates: {kept}")

# ---------------- 4. Difference of the standardized anomalies by group ----------------
difference = standardized_anomalies(cci_values, times.month.values) - standardized_anomalies(era5_values,
                                                                                              times.month.values)
line_styles = {"era5": "-", "cci": "--"}
rows = []
for g in range(N_CLUSTERS):
    lines = []
    for product in PRODUCT_NAMES:
        in_group = group_maps[product][pixels] == g
        values = np.nanmean(difference[:, in_group], axis=1)
        lines.append({"label": f"groups of {PRODUCT_NAMES[product]} ({int(in_group.sum())} pixels)",
                      "values": values, "style": line_styles[product]})
        # Printed summary: mean difference and CCI observed fraction by period
        group_observed = np.nanmean(observed[:, in_group], axis=1)
        text = ""
        for first, last in PERIODS:
            in_period = (years >= first) & (years <= last)
            text += (f" {first}-{last}: difference {values[in_period].mean():+.2f}, "
                     f"observed {group_observed[in_period].mean():.2f};")
        print(f"group {g + 1} ({GROUP_NAMES[g]}), groups of {PRODUCT_NAMES[product]}:{text}")
        yearly = ""
        for year in np.unique(years):
            yearly += f" {year}:{values[years == year].mean():+.2f}"
        print("   yearly difference:" + yearly)
    rows.append({"title": f"Group {g + 1}: {GROUP_NAMES[g]}", "color": THESIS_WARD_COLORS[("era5", 1)][g],
                 "lines": lines})
print("saved:", break_test_plots.plot_difference_by_group(times, rows, kept, str(DIFFERENCE_PATH),
                                                          "CCI − ERA5-Land (std. anomaly)"))

# ---------------- 5. Break test by group (table, all pixels) ----------------
table = pd.read_csv(config.HOMOGENEITY_DIR / f"break_test_cci_vs_era5_1991_2024_clusters{RESULT_SUFFIX}.csv")
table = table[table["version"] == "all pixels"]
row_labels = []
classes = []
changes = []
for product in PRODUCT_NAMES:
    for g in range(N_CLUSTERS):
        part = table[(table["clustering"] == PRODUCT_NAMES[product]) & (table["cluster"] == g + 1)]
        part = part.set_index("date").loc[kept]
        row_labels.append(f"{PRODUCT_NAMES[product]} group {g + 1}, {GROUP_NAMES[g]} ({int(part['n_pixels'].iloc[0])} px)")
        row_classes = []
        for d in kept:
            if not part.loc[d, "tested"]:
                row_classes.append(0)
            elif part.loc[d, "mean_break"] and part.loc[d, "variance_break"]:
                row_classes.append(4)
            elif part.loc[d, "variance_break"]:
                row_classes.append(3)
            elif part.loc[d, "mean_break"]:
                row_classes.append(2)
            else:
                row_classes.append(1)
        classes.append(row_classes)
        changes.append(part["level_change"].values)
print("saved:", break_test_plots.plot_cluster_summary(
    row_labels, kept, np.array(classes, dtype=float), np.array(changes, dtype=float), lat, lon, None, "",
    str(BREAK_FIGURE_DIR / "thesis_break_test_by_cluster.png"), show_title=False))

# ---------------- 6. Break test per pixel ----------------
results = xr.open_dataset(config.HOMOGENEITY_DIR / f"break_test_cci_vs_era5_1991_2024_pixels{RESULT_SUFFIX}.nc")
if list(results["date"].values) != kept:
    raise ValueError("the tested dates of the saved results are not the expected ones")
class_maps = []
for d in range(len(kept)):
    class_maps.append(results["result_class"].values[d])
flagged = results["cci_no_observations"].values == 1
print("saved:", break_test_plots.plot_class_maps(
    lat, lon, kept, class_maps, flagged, FLAGGED_LABEL, "",
    str(BREAK_FIGURE_DIR / "thesis_break_test_pixel_results.png"), show_title=False))

# Percentage of tested pixels with a level break, by group, and the sign of the change
for product in PRODUCT_NAMES:
    print(f"level breaks by group of {PRODUCT_NAMES[product]} (% of tested pixels; negative / positive):")
    for d in range(len(kept)):
        text = ""
        for g in range(N_CLUSTERS):
            in_group = group_maps[product] == g
            tested = results["tested"].values[d][in_group] == 1
            level = results["mean_break"].values[d][in_group] == 1
            change = results["level_change"].values[d][in_group]
            negative = int((level & (change < 0)).sum())
            positive = int((level & (change > 0)).sum())
            text += f" g{g + 1} {100.0 * level.sum() / tested.sum():4.1f} % ({negative}-/{positive}+);"
        print(f"   {kept[d]}:{text}")

# ---------------- 7. Checks ----------------
if np.isnan(difference).all(axis=0).any():
    raise ValueError("some pixel has no standardized anomaly")
print("total pixels with a level break at some date:",
      int(((results["mean_break"].values == 1).any(axis=0) & pixels).sum()))
