"""
DBSCAN parameter sweep: do clusters appear for some eps and min_samples, or is the behaviour of the
STL trend a continuum whatever the parameters?

Two distances between pixels (each one with its own eps grid, chosen from the k-distance graphs):
  - "correlation": 1 - r, only the SHAPE of the trend curves (as in run_dbscan.py);
  - "euclidean": Euclidean distance between the curves centred in time, SHAPE AND AMPLITUDE in m3/m3
    (as in Ward). One grid for all windows, so the same eps means the same in every window.
For each distance, window and product, DBSCAN is run for every (eps, min_samples) of the grid.

Criterion, fixed before looking at the results: there is structure only if at least 2 large clusters
(>= LARGE_CLUSTER_PIXELS pixels) appear over a wide zone of the grid (several neighbouring cells), not
in an isolated cell.

Input: STL trend of the 1000 pixels of the Iberia mask, ERA5-Land and CCI separately, without lat/lon.
Output (only figures; the labels are not saved):
    figures\\clustering\\02_dbscan\\sweep_<distance>_<N>y.png
It prints, for each distance, window and product, the cells of the grid with >= 2 large clusters and
the sizes of those clusters.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\run_dbscan_sweep.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.dbscan import dbscan_sweep  # noqa: E402
from clustering.hierarchical import centred_curves  # noqa: E402
from clustering.shape import correlation_distance, euclidean_distance, pixel_curves  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
MIN_SAMPLES = [5, 10, 15, 20, 30, 40, 50]
LARGE_CLUSTER_PIXELS = 50        # a cluster is "large" with at least 50 pixels (5 % of the mask)
DISTANCES = ["correlation", "euclidean"]

EPS_GRID = {}
# 1 - r: 0.02 to 0.30 in steps of 0.02 (15 values)
EPS_GRID["correlation"] = []
for step in range(1, 16):
    EPS_GRID["correlation"].append(round(0.02 * step, 3))
# Euclidean (m3/m3): 0.010 to 0.160 in steps of 0.005 (31 values)
EPS_GRID["euclidean"] = []
for step in range(31):
    EPS_GRID["euclidean"].append(round(0.010 + 0.005 * step, 3))

EPS_LABEL = {"correlation": "eps (distance 1 − r)",
             "euclidean": "eps (Euclidean distance, m³ m⁻³)"}
DISTANCE_TITLE = {"correlation": "distance 1 − r (shape only)",
                  "euclidean": "Euclidean distance between centred curves (shape and amplitude, as in Ward)"}
OUT_DIR = config.FIGURES_DIR / "clustering" / "02_dbscan"
N_PIXELS = 1000                  # pixels of the Iberia mask

# ---------------- steps ----------------
saved = []
for years in TREND_WINDOWS_YEARS:
    # Curves of each product for this window
    curves_of_product = {}
    for product in PRODUCTS_TO_RUN:
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, _ = pixel_curves(trend)
        assert curves.shape == (N_PIXELS, trend.sizes["time"]), f"{product} {years}y: unexpected shape"
        curves_of_product[product] = curves

    for distance_name in DISTANCES:
        results = {}
        for product in PRODUCTS_TO_RUN:
            if distance_name == "correlation":
                distance = correlation_distance(curves_of_product[product])
            else:
                distance = euclidean_distance(centred_curves(curves_of_product[product]))
            assert np.allclose(distance, distance.T) and np.isfinite(distance).all()

            result = dbscan_sweep(distance, EPS_GRID[distance_name], MIN_SAMPLES, LARGE_CLUSTER_PIXELS)
            results[PRODUCTS[product]["label"]] = result

            # Cells with at least 2 large clusters
            print(f"\n{distance_name} · {window_name(years)} · {product}: cells with >= 2 clusters of "
                  f">= {LARGE_CLUSTER_PIXELS} pixels")
            n_cells = 0
            for min_samples in MIN_SAMPLES:
                for eps in EPS_GRID[distance_name]:
                    large_sizes = result["large_sizes"][(min_samples, eps)]
                    if len(large_sizes) >= 2:
                        n_cells = n_cells + 1
                        print(f"    min_samples {min_samples:2d}, eps {eps:<6g}: sizes {large_sizes}")
            total_cells = len(MIN_SAMPLES) * len(EPS_GRID[distance_name])
            print(f"    {n_cells} of {total_cells} cells")

        title = (f"DBSCAN parameter sweep, STL trend ({window_name(years)} window), "
                 f"{DISTANCE_TITLE[distance_name]}")
        path = OUT_DIR / f"sweep_{distance_name}_{years}y.png"
        saved.append(plots.plot_dbscan_sweep(results, EPS_GRID[distance_name], MIN_SAMPLES, EPS_LABEL[distance_name],
                                             LARGE_CLUSTER_PIXELS, title, str(path)))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
