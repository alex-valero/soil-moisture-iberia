"""
Break test of CCI GAPFILLED against ERA5-Land at the sensor change dates of CCI, 1991-2024, per pixel and
for the mean of each Ward cluster.

Method: Preimesberger et al. (2021, IEEE TGRS, doi:10.1109/TGRS.2020.3012896, section III-A), written again
in preprocessing/homogeneity.py (relative_break_test) and checked against the authors' code (pybreaks):
at each tested date, one line CCI = a + b * ERA5-Land on the two periods around it, difference
CCI - (a + |b| * ERA5-Land), Wilcoxon-Mann-Whitney (level) and Fligner-Killeen (spread).

Choices (25-nov-2026):
  - Series: monthly soil moisture as it is (m3/m3, with its seasonal cycle), as the authors do.
  - Dates: the 13 of 23 sensor changes left by merging periods shorter than 12 months
    (02_preprocessing/plot_cci_sensor_periods.py).
  - Checks: at least 12 months on each side; Spearman correlation > 0.5 with p < 0.05 (text of the paper).
  - alpha = 0.01 (default of the authors' code); no correction for autocorrelation or for the many tests,
    as the authors do.
  - Per pixel (1000) and per Ward cluster (k = 3, STL trend 1 year, 2010-2024) of BOTH products. The cluster
    series is the simple mean of its pixels.
  - Changed on 17-dec-2026: the clusters can also be those of the 1991-2024 trend (1-year window),
    CLUSTER_PERIOD = "1991-2024", the groups used in Section 4.5 of the thesis. The per-pixel results do not
    depend on the clusters. The outputs then get the suffix _clusters1991_2024 and the figures go to the
    subfolder clusters_1991_2024, so that the results with the 2010-2024 clusters are kept.
  - The 81 CCI pixels without any observation in 2010-2024 are tested and flagged; the cluster tests are
    done with and without them.

Outputs (<suffix> is empty with the 2010-2024 clusters and _clusters1991_2024 with those of 1991-2024):
    Data\\SM\\processed\\homogeneity\\break_test_cci_vs_era5_1991_2024_pixels<suffix>.nc
    Data\\SM\\processed\\homogeneity\\break_test_cci_vs_era5_1991_2024_clusters<suffix>.csv
    figures\\stl\\03_long_series\\break_test\\[clusters_1991_2024\\]  (cluster table, result maps, level
    change maps, percentages)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\run_break_test_cci_vs_era5.py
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
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from preprocessing import break_test_plots  # noqa: E402
from preprocessing.homogeneity import (CCI_V091_SENSOR_CHANGES, merge_short_periods, result_class,  # noqa: E402
                                       test_all_dates)
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
SERIES_START = "1991-01"          # first month of the series
SERIES_END = "2025-01"            # month after the last one
MIN_MONTHS = 12                   # shortest period allowed (dates) and fewest months on each side (test)
MIN_SPEARMAN = 0.5
MAX_SPEARMAN_P = 0.05
ALPHA = 0.01
CLUSTER_WINDOW_YEARS = 1
CLUSTER_PERIOD = "1991-2024"      # "2010-2024" (clusters used until 17-dec-2026) or "1991-2024"
N_CLUSTERS = 3
NO_OBSERVATION_PERIOD = ("2010-01-01", "2024-12-31")   # where the 81 pixels have no observation
PRODUCT_NAMES = {"era5": "ERA5-Land", "cci": "CCI"}
OUT_DIR = config.HOMOGENEITY_DIR
FIGURE_DIR = config.FIGURES_DIR / "stl" / "03_long_series" / "break_test"
FLAGGED_LABEL = "CCI pixel without observations (2010-2024)"
OUTPUT_SUFFIX = ""
if CLUSTER_PERIOD == "1991-2024":
    OUTPUT_SUFFIX = "_clusters1991_2024"
    FIGURE_DIR = FIGURE_DIR / "clusters_1991_2024"

# ---------------- 1. Read both products, 1991-2024 ----------------
mask = load_mask()
pixels = mask.values
cci_file = xr.open_dataset(config.MONTHLY_DIR / "cci_monthly_1991_2024.nc")
era5_file = xr.open_dataset(config.MONTHLY_DIR / "era5_monthly_1991_2024.nc")
cci = apply_mask(cci_file["sm"].astype("float64").load(), mask).values
era5 = apply_mask(era5_file["swvl1"].astype("float64").load(), mask).values
gapmask = apply_mask(cci_file["gapmask"].astype("float64").load(), mask)
times = pd.DatetimeIndex(cci_file["time"].values)
if not (pd.DatetimeIndex(era5_file["time"].values) == times).all():
    raise ValueError("the two products do not have the same months")
lat = mask["lat"].values
lon = mask["lon"].values
print(f"months: {len(times)} ({times[0]:%Y-%m} to {times[-1]:%Y-%m}); pixels: {int(pixels.sum())}")

# The CCI pixels without any observation in 2010-2024
observed = gapmask.sel(time=slice(NO_OBSERVATION_PERIOD[0], NO_OBSERVATION_PERIOD[1])).mean("time").values
no_observations = pixels & (observed == 0)
print(f"CCI pixels without observations in 2010-2024: {int(no_observations.sum())}")

# ---------------- 2. Dates to test ----------------
change_dates = []
for date, name in CCI_V091_SENSOR_CHANGES:
    change_dates.append(date)
kept, dropped = merge_short_periods(SERIES_START, SERIES_END, change_dates, MIN_MONTHS)
n_dates = len(kept)
print(f"tested dates: {n_dates}: {kept}")

# ---------------- 3. Test every pixel ----------------
fields = ["tested", "n_before", "n_after", "spearman", "intercept", "slope", "level_change", "wilcoxon_p",
          "mean_break", "fligner_statistic", "fligner_p", "variance_break"]
pixel_results = {}
for field in fields:
    pixel_results[field] = np.full((n_dates,) + pixels.shape, np.nan)
pixel_class = np.full((n_dates,) + pixels.shape, np.nan)
rows_index, cols_index = np.nonzero(pixels)
for k in range(len(rows_index)):
    i = rows_index[k]
    j = cols_index[k]
    results = test_all_dates(cci[:, i, j], era5[:, i, j], times, kept, SERIES_START, SERIES_END, MIN_MONTHS,
                             MIN_SPEARMAN, MAX_SPEARMAN_P, ALPHA)
    for d in range(n_dates):
        for field in fields:
            pixel_results[field][d, i, j] = float(results[d][field])
        pixel_class[d, i, j] = result_class(results[d])
print("pixels tested")

# ---------------- 4. Ward clusters of both products (1-year trend, CLUSTER_PERIOD) ----------------
cluster_maps = {}
for product in PRODUCT_NAMES:
    if CLUSTER_PERIOD == "1991-2024":
        cluster_path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{CLUSTER_WINDOW_YEARS}y.nc"
    else:
        cluster_path = stl_result_path(product, CLUSTER_WINDOW_YEARS)
    trend = load_stl_cube(str(cluster_path))["trend"]
    curves, valid = pixel_curves(trend)
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), N_CLUSTERS))
    cluster_maps[product] = values_to_map(labels, valid)
    print(f"{PRODUCT_NAMES[product]} clusters: sizes {np.bincount(labels).tolist()}")

# ---------------- 5. Test the mean of each cluster, with and without the 81 pixels ----------------
versions = {"all pixels": pixels, "without the 81": pixels & ~no_observations}
table_rows = []
summary_labels = []
summary_classes = []
summary_changes = []
for product in PRODUCT_NAMES:
    for c in range(N_CLUSTERS):
        for version in versions:
            in_series = (cluster_maps[product] == c) & versions[version]
            cci_mean = cci[:, in_series].mean(axis=1)
            era5_mean = era5[:, in_series].mean(axis=1)
            results = test_all_dates(cci_mean, era5_mean, times, kept, SERIES_START, SERIES_END, MIN_MONTHS,
                                     MIN_SPEARMAN, MAX_SPEARMAN_P, ALPHA)
            label = f"{PRODUCT_NAMES[product]} cluster {c + 1}, {version} ({int(in_series.sum())} px)"
            classes = []
            changes = []
            for d in range(n_dates):
                row = {"clustering": PRODUCT_NAMES[product], "cluster": c + 1, "version": version,
                       "n_pixels": int(in_series.sum()), "date": kept[d]}
                for field in fields:
                    row[field] = results[d][field]
                row["reason"] = results[d]["reason"]
                row["spearman_p"] = results[d]["spearman_p"]
                table_rows.append(row)
                classes.append(result_class(results[d]))
                changes.append(results[d]["level_change"])
            summary_labels.append(label)
            summary_classes.append(classes)
            summary_changes.append(changes)
table = pd.DataFrame(table_rows)

# ---------------- 6. Save ----------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
data_vars = {}
for field in fields:
    data_vars[field] = (("date", "lat", "lon"), pixel_results[field].astype("float32"))
data_vars["result_class"] = (("date", "lat", "lon"), pixel_class.astype("float32"))
data_vars["cci_no_observations"] = (("lat", "lon"), no_observations.astype("int8"))
for product in PRODUCT_NAMES:
    data_vars[f"ward_cluster_{product}"] = (("lat", "lon"), (cluster_maps[product] + 1).astype("float32"))
dataset = xr.Dataset(data_vars, coords={"date": kept, "lat": lat, "lon": lon})
dataset.attrs = {
    "description": "Break test of CCI GAPFILLED against ERA5-Land at CCI sensor change dates, 1991-2024 "
                   "(Preimesberger et al. 2021, section III-A); run_break_test_cci_vs_era5.py",
    "result_class": "0 not tested, 1 no break, 2 level break, 3 spread break, 4 level and spread break",
    "level_change": "median difference after minus median difference before, m3/m3",
    "settings": f"alpha {ALPHA}; at least {MIN_MONTHS} months each side; Spearman > {MIN_SPEARMAN} with "
                f"p < {MAX_SPEARMAN_P}; the month of the change belongs to the period after",
    "ward_cluster": f"Ward cluster (1-3) of the 1-year STL trend {CLUSTER_PERIOD} of each product",
}
pixel_path = OUT_DIR / f"break_test_cci_vs_era5_1991_2024_pixels{OUTPUT_SUFFIX}.nc"
table_path = OUT_DIR / f"break_test_cci_vs_era5_1991_2024_clusters{OUTPUT_SUFFIX}.csv"
# Never overwrite earlier results
for path in [pixel_path, table_path]:
    if path.exists():
        raise FileExistsError(f"{path} already exists; rename or remove it first")
dataset.to_netcdf(pixel_path)
table.to_csv(table_path, index=False)
print("saved:", pixel_path)
print("saved:", table_path)

# ---------------- 7. Checks ----------------
tested = pixel_results["tested"][:, pixels]
if np.isnan(tested).any():
    raise ValueError("some pixel inside the mask has no result")
outside = pixel_class[:, ~pixels]
if np.isfinite(outside).any():
    raise ValueError("pixels outside the mask have results")
for d in range(n_dates):
    classes_d = pixel_class[d][pixels]
    counts = []
    for value in range(5):
        counts.append(int((classes_d == value).sum()))
    print(f"{kept[d]}: not tested {counts[0]}, no break {counts[1]}, level {counts[2]}, spread {counts[3]}, "
          f"both {counts[4]}")

# ---------------- 8. Figures ----------------
title_end = f"alpha = {ALPHA}; ESA CCI SM GAPFILLED vs ERA5-Land, monthly, 1991-2024"
summary_maps = {}
for product in PRODUCT_NAMES:
    summary_maps[f"{PRODUCT_NAMES[product]} Ward clusters (1-year trend, {CLUSTER_PERIOD})"] = cluster_maps[product]
print("saved:", break_test_plots.plot_cluster_summary(
    summary_labels, kept, np.array(summary_classes, dtype=float), np.array(summary_changes, dtype=float),
    lat, lon, summary_maps,
    f"Break test of CCI against ERA5-Land by Ward cluster (mean of the cluster pixels); {title_end}",
    str(FIGURE_DIR / "break_test_by_cluster.png")))

class_maps = []
for d in range(n_dates):
    class_maps.append(pixel_class[d])
print("saved:", break_test_plots.plot_class_maps(
    lat, lon, kept, class_maps, no_observations, FLAGGED_LABEL,
    f"Break test of CCI against ERA5-Land per pixel, result at each tested sensor change date; {title_end}",
    str(FIGURE_DIR / "break_test_pixel_results.png")))

change_maps = []
all_changes = []
for d in range(n_dates):
    level_break = pixel_results["mean_break"][d] == 1
    change_map = np.where(level_break, pixel_results["level_change"][d], np.nan)
    tested_map = np.where(pixels, pixel_results["tested"][d], np.nan)
    change_maps.append((change_map, tested_map))
    all_changes.extend(np.abs(change_map[np.isfinite(change_map)]).tolist())
limit = float(np.percentile(all_changes, 95))
print("saved:", break_test_plots.plot_level_change_maps(
    lat, lon, kept, change_maps, no_observations, FLAGGED_LABEL, limit,
    f"Level change of CCI relative to ERA5-Land where the level break is significant; {title_end}\n"
    f"Colour scale: 95th percentile of the absolute changes ({limit:.3f} m³ m⁻³)",
    str(FIGURE_DIR / "break_test_level_change.png")))

percent_panels = []
for break_field, break_name in [("mean_break", "level break"), ("variance_break", "spread break")]:
    row_panels = []
    for product in PRODUCT_NAMES:
        bars = []
        for c in range(N_CLUSTERS):
            in_cluster = cluster_maps[product] == c
            values = []
            for d in range(n_dates):
                tested_d = pixel_results["tested"][d][in_cluster] == 1
                breaks_d = pixel_results[break_field][d][in_cluster] == 1
                if tested_d.sum() > 0:
                    values.append(100.0 * breaks_d.sum() / tested_d.sum())
                else:
                    values.append(np.nan)
            bars.append({"label": f"cluster {c + 1} ({int(in_cluster.sum())} px)", "values": values})
        row_panels.append({"title": f"{break_name}, {PRODUCT_NAMES[product]} Ward clusters", "bars": bars})
    percent_panels.append(row_panels)
note = (f"Without correcting for the many tests, with alpha = {ALPHA} about {100 * ALPHA:g} % of the tested "
        f"pixels show a break by chance at each date and test (about {int(1000 * ALPHA)} of 1000 pixels), even "
        f"if CCI were homogeneous. Neighbouring pixels are not independent, so the percentages can also go "
        f"up together by chance.")
print("saved:", break_test_plots.plot_break_percentages(
    kept, percent_panels, 100 * ALPHA, note,
    f"Percentage of tested pixels with a break, by tested date and Ward cluster; {title_end}",
    str(FIGURE_DIR / "break_test_percentages.png")))
