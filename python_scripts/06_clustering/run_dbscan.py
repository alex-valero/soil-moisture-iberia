"""
Step 2 of the DBSCAN clustering: DBSCAN on the SHAPE of the STL trend (distance 1 - r), for each
product and window.

Input: STL trend of the 1000 pixels of the Iberia mask, ERA5-Land and CCI separately, without
lat/lon. Clusters are numbered by size (1 = largest). Next to each cluster map: the Theil-Sen slope of
the same STL trend (2010-2024), to see how much each region changes (the shape distance ignores it).

Output (only figures; the labels are not saved): one figure per min_samples value
    figures\\clustering\\02_dbscan\\dbscan_eps<eps>_minsamples<k>.png
It prints, for each min_samples, product and window: number of clusters, their sizes and the noise.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\run_dbscan.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.dbscan import dbscan_labels, relabel_by_size  # noqa: E402
from clustering.shape import correlation_distance, pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402
from stl_tools.slopes import slope_map  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
EPS = 0.1                      # DBSCAN radius, on the 1 - r scale (0.1 = neighbours with r >= 0.9)
MIN_SAMPLES = [10, 20]         # one figure per value
OUT_DIR = config.FIGURES_DIR / "clustering" / "02_dbscan"

# ---------------- 1. Distances and slopes ----------------
windows = []
for years in TREND_WINDOWS_YEARS:
    windows.append(window_name(years))

distances = {}    # distances[(product, window)] -> (n, n) matrix of 1 - r
valid = {}        # valid[(product, window)] -> (lat, lon) map of the pixels used
slopes = {}       # slopes[(product, window)] -> (lat, lon) Theil-Sen slope
for product in PRODUCTS_TO_RUN:
    for years in TREND_WINDOWS_YEARS:
        key = (product, window_name(years))
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, valid[key] = pixel_curves(trend)
        distances[key] = correlation_distance(curves)
        slopes[key] = slope_map(trend, "theilsen").values
        lat = trend["lat"].values
        lon = trend["lon"].values

all_slopes = np.stack(list(slopes.values()))
slope_limit = float(np.nanpercentile(np.abs(all_slopes), 98))   # same colour scale for all slope maps

# ---------------- 2. DBSCAN and figures ----------------
for min_samples in MIN_SAMPLES:
    rows = []
    for product in PRODUCTS_TO_RUN:
        label = PRODUCTS[product]["label"]
        cluster_maps = {}
        slope_maps = {}
        for window in windows:
            key = (product, window)
            labels = relabel_by_size(dbscan_labels(distances[key], EPS, min_samples))
            assert len(labels) == int(valid[key].sum())
            if (labels >= 0).any():
                sizes = np.bincount(labels[labels >= 0]).tolist()
            else:
                sizes = []
            n_noise = int((labels == -1).sum())
            print(f"min_samples={min_samples:2d} {product:4s} {window:8s}: {len(sizes)} clusters, "
                  f"sizes {sizes}, noise {n_noise}")
            cluster_maps[window] = values_to_map(labels, valid[key])
            slope_maps[window] = slopes[key]
        rows.append({"label": label, "kind": "clusters", "maps": cluster_maps})
        rows.append({"label": label, "kind": "slope", "maps": slope_maps})

    title = f"DBSCAN on the shape of the STL trend (distance 1 − r), eps = {EPS:g}, min_samples = {min_samples}"
    path = plots.plot_cluster_maps(rows, windows, lat, lon, slope_limit, title,
                                   str(OUT_DIR / f"dbscan_eps{EPS:g}_minsamples{min_samples}.png"))
    print("saved:", path)
