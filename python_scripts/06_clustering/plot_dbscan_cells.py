"""
DBSCAN at selected cells of the parameter sweep (run_dbscan_sweep.py), 5-year window: WHICH pixels
form the clusters, and whether ERA5-Land and CCI (and the different cells) give similar groups.

Cells (rule fixed before looking at the maps): every (min_samples, eps) of the 5-year sweep where at
least one of the two products gives >= 2 large clusters (>= LARGE_CLUSTER_PIXELS pixels). Each cell is
run on BOTH products. Both distances of the sweep:
  - "correlation": 1 - r, only the shape of the trend curves;
  - "euclidean": Euclidean distance between the curves centred in time (shape and amplitude, m3/m3).

Output (only figures; the labels are not saved), in figures\\clustering\\02_dbscan\\cells\\:
    maps_<distance>_5y.png     one row per cell, ERA5-Land and CCI cluster maps (clusters by size, noise grey)
    curves_<distance>_5y.png   same layout, mean centred trend curve of each large cluster and of the noise
It prints the sizes of the clusters of every cell and the Jaccard index (pixels in both / pixels in
any) between the SECOND largest clusters (when they are large): ERA5-Land vs CCI in the same cell, and
between cells within each product and across products.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_dbscan_cells.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.dbscan import dbscan_labels, jaccard_index, relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves  # noqa: E402
from clustering.shape import correlation_distance, euclidean_distance, pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOW_YEARS = 5
LARGE_CLUSTER_PIXELS = 50        # same definition of "large" as in run_dbscan_sweep.py
DISTANCES = ["correlation", "euclidean"]

# (min_samples, eps) cells of the 5-year sweep with >= 2 large clusters in ERA5-Land or in CCI
# (printed by run_dbscan_sweep.py), sorted by min_samples and eps
CELLS = {}
CELLS["correlation"] = [(5, 0.04), (10, 0.04), (15, 0.02), (15, 0.04), (15, 0.06), (20, 0.04), (20, 0.06),
                        (30, 0.04), (30, 0.06), (30, 0.08), (40, 0.06), (40, 0.08), (50, 0.06), (50, 0.08),
                        (50, 0.1)]
CELLS["euclidean"] = [(5, 0.02), (10, 0.025), (15, 0.025), (20, 0.03), (20, 0.04), (30, 0.025), (40, 0.035)]

DISTANCE_TITLE = {"correlation": "distance 1 − r (shape only)",
                  "euclidean": "Euclidean distance between centred curves (shape and amplitude)"}
OUT_DIR = config.FIGURES_DIR / "clustering" / "02_dbscan" / "cells"
N_PIXELS = 1000                  # pixels of the Iberia mask


def print_jaccard_table(row_names, row_groups, column_names, column_groups):
    """Print a table of the Jaccard index between every row group and every column group."""
    header = "    " + " " * 16
    for name in column_names:
        header = header + f"{name:>16s}"
    print(header)
    for i in range(len(row_names)):
        line = f"    {row_names[i]:16s}"
        for j in range(len(column_names)):
            line = line + f"{jaccard_index(row_groups[i], column_groups[j]):16.2f}"
        print(line)


# ---------------- 1. Curves of each product ----------------
curves = {}       # curves[product] -> (n_pixels, n_months) STL trend
valid = {}        # valid[product] -> (lat, lon) map of the pixels used
for product in PRODUCTS_TO_RUN:
    trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    curves[product], valid[product] = pixel_curves(trend)
    assert curves[product].shape == (N_PIXELS, trend.sizes["time"]), f"{product}: unexpected shape"
    time = trend["time"].values
    lat = trend["lat"].values
    lon = trend["lon"].values

product_labels = []
for product in PRODUCTS_TO_RUN:
    product_labels.append(PRODUCTS[product]["label"])

saved = []
for distance_name in DISTANCES:
    # ---------------- 2. DBSCAN at every cell ----------------
    print(f"\n===== distance {distance_name}, {window_name(TREND_WINDOW_YEARS)} =====")
    map_rows = []
    curve_rows = []
    second_clusters = {}       # second_clusters[product] -> list of (cell name, True/False members)
    distances = {}             # distances[product] -> (n, n) distance matrix
    for product in PRODUCTS_TO_RUN:
        second_clusters[product] = []
        if distance_name == "correlation":
            distances[product] = correlation_distance(curves[product])
        else:
            distances[product] = euclidean_distance(centred_curves(curves[product]))

    for min_samples, eps in CELLS[distance_name]:
        cell_name = f"min_samples {min_samples}, eps {eps:g}"
        cell_maps = {}
        cell_panels = {}
        for product in PRODUCTS_TO_RUN:
            labels = relabel_by_size(dbscan_labels(distances[product], eps, min_samples))
            assert len(labels) == N_PIXELS

            if (labels >= 0).any():
                sizes = np.bincount(labels[labels >= 0]).tolist()
            else:
                sizes = []
            print(f"  {cell_name:24s} {product:4s}: sizes {sizes}, noise {int((labels == -1).sum())}")

            label = PRODUCTS[product]["label"]
            cell_maps[label] = values_to_map(labels, valid[product])
            cell_panels[label] = (centred_curves(curves[product]), labels)
            if len(sizes) >= 2 and sizes[1] >= LARGE_CLUSTER_PIXELS:
                second_clusters[product].append((cell_name, labels == 1))

        map_rows.append({"label": cell_name, "kind": "clusters", "maps": cell_maps})
        curve_rows.append({"label": cell_name, "panels": cell_panels})

    # ---------------- 3. Jaccard index between the second largest clusters ----------------
    groups = {}
    names = {}
    for product in PRODUCTS_TO_RUN:
        names[product] = []
        groups[product] = []
        for cell_name, members in second_clusters[product]:
            names[product].append(cell_name.replace("min_samples ", "ms ").replace(", eps ", "/"))
            groups[product].append(members)
    for product in PRODUCTS_TO_RUN:
        if len(groups[product]) >= 2:
            print(f"\n  Jaccard, second largest clusters between cells, {product}:")
            print_jaccard_table(names[product], groups[product], names[product], groups[product])
    if len(groups["era5"]) >= 1 and len(groups["cci"]) >= 1:
        print("\n  Jaccard, second largest clusters, rows ERA5-Land, columns CCI:")
        print_jaccard_table(names["era5"], groups["era5"], names["cci"], groups["cci"])

    # ---------------- 4. Figures ----------------
    title = (f"DBSCAN at selected cells of the sweep, STL trend ({window_name(TREND_WINDOW_YEARS)} window), "
             f"{DISTANCE_TITLE[distance_name]}")
    path = OUT_DIR / f"maps_{distance_name}_{TREND_WINDOW_YEARS}y.png"
    saved.append(plots.plot_cluster_maps(map_rows, product_labels, lat, lon, None, title, str(path)))

    curve_title = (f"{title}\nMean of the centred curves of each cluster with >= {LARGE_CLUSTER_PIXELS} "
                   f"pixels, and of the noise")
    path = OUT_DIR / f"curves_{distance_name}_{TREND_WINDOW_YEARS}y.png"
    saved.append(plots.plot_cluster_mean_curves(curve_rows, product_labels, time, LARGE_CLUSTER_PIXELS,
                                                "STL trend − pixel mean (m³ m⁻³)", curve_title, str(path)))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
