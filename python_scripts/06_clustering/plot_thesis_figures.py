"""
Figures of the clustering section of the thesis (Results, Section 4.3).

Changed on 16-dec-2026: one clustering for the whole thesis, Ward on the 1-year STL trend
(13 months), 2010-2024, k = 3. The order of the section is DBSCAN (1-year window, as Ward; until 16-dec-2026 the 5-year window),
gap statistic of the 5- and 1-year windows (neither gives a clear number of groups), dendrogram and
groups of the 1-year window. Reason for the 1-year window: it follows the dry and wet years one by one,
so pixels are grouped by the years they share; the groups are almost the same in both products.

Same inputs and settings as the working scripts of this folder (only the layout changes):
  1. Ward groups (as plot_ward_clusters.py), 1-year window: map of the 3 groups of each product and the
     centred curves of each group, with the 1-year trend (the input of the clustering) and the 5-year
     trend (CURVE_WINDOWS_YEARS, added on 16-dec-2026), without the slope maps.
  2. Ward dendrogram (as plot_dendrograms.py), 1-year window, both products, with the cut into 3 groups.
  3. Gap statistic (as plot_gap_statistic.py): only Gap(k) +- s_k, 5- and 1-year windows, both products.
  4. DBSCAN (as run_dbscan.py and run_dbscan_sweep.py, distance 1 - r), 1-year window: map of the
     clusters with eps = 0.1 and MinPts = 10 of each product, and the number of clusters with >= 50
     pixels over the whole sweep.

Colours of the Ward groups: THESIS_WARD_COLORS of clustering/plots.py. With the 1-year window the groups
are numbered by size and the numbers already match between products (1 north, 2 south-west, 3 east);
the pairing is checked with the correlation between the mean curves of the groups, printed here.

Input: STL trend (1- and 5-year windows) of the 1000 pixels of the Iberia mask, each product separately.
Output (only figures; the labels are not saved):
    figures\\clustering\\04_hierarchical\\thesis_ward_3clusters_1y.png
    figures\\clustering\\04_hierarchical\\thesis_dendrogram_1y.png
    figures\\clustering\\04_hierarchical\\thesis_gap_statistic_5y_1y.png
    figures\\clustering\\02_dbscan\\thesis_dbscan_1y.png
It prints the group sizes, the merge heights, the extremes of the group mean curves, the gap values
and the DBSCAN cluster sizes.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_thesis_figures.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.dbscan import dbscan_labels, dbscan_sweep, relabel_by_size  # noqa: E402
from clustering.gap import gap_statistic  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.matching import group_mean_curves  # noqa: E402
from clustering.shape import correlation_distance, pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.plots import WINDOW_COLORS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
WARD_WINDOW_YEARS = 1          # window of the Ward groups used in the whole thesis
DBSCAN_WINDOW_YEARS = 1        # window of the DBSCAN figure (5 until 16-dec-2026)
GAP_WINDOWS_YEARS = [5, 1]     # windows of the gap statistic figure
CURVE_WINDOWS_YEARS = [1, 5]   # trends drawn for the Ward groups (one row per window)
N_CLUSTERS = 3                 # Ward: number of groups the tree is cut into
LAST_MERGES = 30               # dendrogram: merges drawn at the top of the tree
MAX_K = 10                     # gap statistic: k = 1 .. 10
N_REFERENCES = 100             # gap statistic: B reference data sets
SEED = 0                       # gap statistic: start of the random generator
DBSCAN_EPS = 0.1               # DBSCAN map: radius on the 1 - r scale
DBSCAN_MIN_SAMPLES = 10        # DBSCAN map: MinPts
SWEEP_MIN_SAMPLES = [5, 10, 15, 20, 30, 40, 50]
SWEEP_EPS = []                 # 1 - r: 0.02 to 0.30 in steps of 0.02 (as in run_dbscan_sweep.py)
for step in range(1, 16):
    SWEEP_EPS.append(round(0.02 * step, 3))
LARGE_CLUSTER_PIXELS = 50      # a cluster is "large" with at least 50 pixels (5 % of the mask)
N_PIXELS = 1000                # pixels of the Iberia mask
HIERARCHICAL_DIR = config.FIGURES_DIR / "clustering" / "04_hierarchical"
DBSCAN_DIR = config.FIGURES_DIR / "clustering" / "02_dbscan"

# Colours of the Ward groups: THESIS_WARD_COLORS of clustering/plots.py (shared with the figures of the
# drivers section, so that each group has the same colour in every figure of the thesis)
WARD_COLORS = plots.THESIS_WARD_COLORS



def product_curves(product, years):
    """Curves, centred curves and valid-pixel map of the STL trend of one product and window."""
    trend = load_stl_cube(stl_result_path(product, years))["trend"]
    curves, valid = pixel_curves(trend)
    curves_centred = centred_curves(curves)
    # Checks: every pixel of the mask, no NaN, each centred curve with zero mean in time
    assert curves.shape == (N_PIXELS, trend.sizes["time"]) and np.isfinite(curves).all()
    assert np.allclose(curves_centred.mean(axis=1), 0.0)
    return {"curves": curves, "curves_centred": curves_centred, "valid": valid, "time": trend["time"].values,
            "lat": trend["lat"].values, "lon": trend["lon"].values}


# ---------------- 1. Curves of each product and window ----------------
data = {}   # data[(product, years)]
windows_needed = [WARD_WINDOW_YEARS, DBSCAN_WINDOW_YEARS]
for years in GAP_WINDOWS_YEARS + CURVE_WINDOWS_YEARS:
    if years not in windows_needed:
        windows_needed.append(years)
for product in PRODUCTS_TO_RUN:
    for years in windows_needed:
        data[(product, years)] = product_curves(product, years)
lat = data[(PRODUCTS_TO_RUN[0], WARD_WINDOW_YEARS)]["lat"]
lon = data[(PRODUCTS_TO_RUN[0], WARD_WINDOW_YEARS)]["lon"]
time = data[(PRODUCTS_TO_RUN[0], WARD_WINDOW_YEARS)]["time"]

saved = []

# ---------------- 2. Ward groups and dendrogram (1-year window) ----------------
window = window_name(WARD_WINDOW_YEARS)
summary_products = {}
trees = {window: {}}
mean_curves = {}
for product in PRODUCTS_TO_RUN:
    label = PRODUCTS[product]["label"]
    curves = data[(product, WARD_WINDOW_YEARS)]["curves_centred"]
    tree = ward_linkage(curves)
    labels = relabel_by_size(cut_tree(tree, N_CLUSTERS))
    assert len(labels) == N_PIXELS and set(labels) == set(range(N_CLUSTERS))
    print(f"Ward {product:4s} {window}: group sizes {np.bincount(labels).tolist()}; "
          f"last 5 merge heights {np.round(tree[-5:, 2][::-1], 2).tolist()}")
    summary_products[label] = {
        "clusters": values_to_map(labels, data[(product, WARD_WINDOW_YEARS)]["valid"]),
        "curves": curves,
        "curve_rows": [],
        "labels": labels,
        "colors": WARD_COLORS[(product, WARD_WINDOW_YEARS)],
    }
    for years in CURVE_WINDOWS_YEARS:
        summary_products[label]["curve_rows"].append(
            (f"{window_name(years)} trend", data[(product, years)]["curves_centred"]))
    trees[window][label] = tree
    mean_curves[product] = group_mean_curves(curves, labels, N_CLUSTERS)
    # Extremes of the mean 5-year trend of each group (to describe them in the text)
    for years in CURVE_WINDOWS_YEARS:
        if years == WARD_WINDOW_YEARS:
            continue
        curves_years = data[(product, years)]["curves_centred"]
        for g in range(N_CLUSTERS):
            curve = curves_years[labels == g].mean(axis=0)
            i_max = int(np.argmax(curve))
            i_min = int(np.argmin(curve))
            print(f"    {window_name(years)} trend, group {g + 1}: max {curve[i_max]:+.3f} ({str(time[i_max])[:7]}), "
                  f"min {curve[i_min]:+.3f} ({str(time[i_min])[:7]}), end {curve[-1]:+.3f}")
    # Extremes of the mean curve of each group (to describe them in the text)
    for g in range(N_CLUSTERS):
        curve = mean_curves[product][g]
        i_max = int(np.argmax(curve))
        i_min = int(np.argmin(curve))
        print(f"    group {g + 1}: max {curve[i_max]:+.3f} ({str(time[i_max])[:7]}), "
              f"min {curve[i_min]:+.3f} ({str(time[i_min])[:7]}), start {curve[0]:+.3f}, end {curve[-1]:+.3f}, "
              f"std {curve.std():.4f}")

# Pairing check: correlation between the mean curves (rows ERA5-Land groups, columns CCI groups)
correlation = np.corrcoef(mean_curves["era5"], mean_curves["cci"])[:N_CLUSTERS, N_CLUSTERS:]
print(f"\nr between group mean curves, {window} (rows ERA5-Land 1-3, columns CCI 1-3):")
print(np.round(correlation, 2))

title = f"Ward clustering of the centred STL trend ({window} window), {N_CLUSTERS} groups"
saved.append(plots.plot_cluster_summary(summary_products, time, lat, lon, None,
                                        "STL trend − pixel mean (m³ m⁻³)", title,
                                        str(HIERARCHICAL_DIR / f"thesis_ward_{N_CLUSTERS}clusters_{WARD_WINDOW_YEARS}y.png"),
                                        show_slope=False, show_title=False))

title = (f"Ward dendrograms of the centred STL trend ({window} window, Euclidean, m³ m⁻³); "
         f"last {LAST_MERGES} merges")
saved.append(plots.plot_dendrograms(trees, LAST_MERGES, title,
                                    str(HIERARCHICAL_DIR / f"thesis_dendrogram_{WARD_WINDOW_YEARS}y.png"),
                                    cut_clusters=N_CLUSTERS, show_title=False))

# ---------------- 3. Gap statistic (5- and 1-year windows) ----------------
gap_results = {}
for years in GAP_WINDOWS_YEARS:
    for product in PRODUCTS_TO_RUN:
        result = gap_statistic(data[(product, years)]["curves_centred"], MAX_K, N_REFERENCES, SEED)
        gap_results[f"{PRODUCTS[product]['label']}, {window_name(years)}"] = result
        print(f"\nGap {product} {window_name(years)} (B = {N_REFERENCES}, seed {SEED})")
        print("     k     Gap(k)       s_k")
        for i in range(MAX_K):
            print(f"    {result['k'][i]:2d} {result['gap'][i]:10.4f} {result['s'][i]:9.4f}")
        print(f"    chosen k: {result['best_k']}")

title = f"Gap statistic of the Ward clustering of the centred STL trend, B = {N_REFERENCES}"
gap_name = "thesis_gap_statistic"
for years in GAP_WINDOWS_YEARS:
    gap_name += f"_{years}y"
saved.append(plots.plot_gap_statistic(gap_results, title, str(HIERARCHICAL_DIR / f"{gap_name}.png"),
                                      show_dispersion=False, n_columns=len(PRODUCTS_TO_RUN), show_title=False))

# ---------------- 4. DBSCAN map and sweep (DBSCAN_WINDOW_YEARS) ----------------
window = window_name(DBSCAN_WINDOW_YEARS)
dbscan_maps = {}
sweeps = {}
for product in PRODUCTS_TO_RUN:
    label = PRODUCTS[product]["label"]
    distance = correlation_distance(data[(product, DBSCAN_WINDOW_YEARS)]["curves"])
    assert np.allclose(distance, distance.T) and np.isfinite(distance).all()

    labels = relabel_by_size(dbscan_labels(distance, DBSCAN_EPS, DBSCAN_MIN_SAMPLES))
    if (labels >= 0).any():
        sizes = np.bincount(labels[labels >= 0]).tolist()
    else:
        sizes = []
    print(f"\nDBSCAN {product:4s} eps {DBSCAN_EPS:g}, MinPts {DBSCAN_MIN_SAMPLES}: {len(sizes)} clusters, "
          f"sizes {sizes}, noise {int((labels == -1).sum())}")
    dbscan_maps[label] = values_to_map(labels, data[(product, DBSCAN_WINDOW_YEARS)]["valid"])

    sweeps[label] = dbscan_sweep(distance, SWEEP_EPS, SWEEP_MIN_SAMPLES, LARGE_CLUSTER_PIXELS)
    n_cells = int((sweeps[label]["n_large_clusters"] >= 2).sum())
    print(f"    sweep: {n_cells} of {len(SWEEP_EPS) * len(SWEEP_MIN_SAMPLES)} cells with >= 2 clusters "
          f"of >= {LARGE_CLUSTER_PIXELS} pixels")

title = f"DBSCAN on the shape of the STL trend ({window} window, distance 1 − r)"
saved.append(plots.plot_dbscan_summary(dbscan_maps, sweeps, lat, lon, SWEEP_EPS, SWEEP_MIN_SAMPLES,
                                       "ε (distance 1 − r)", LARGE_CLUSTER_PIXELS,
                                       f"ε = {DBSCAN_EPS:g}, MinPts = {DBSCAN_MIN_SAMPLES}", title,
                                       str(DBSCAN_DIR / f"thesis_dbscan_{DBSCAN_WINDOW_YEARS}y.png"), show_title=False))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
