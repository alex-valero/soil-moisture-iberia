"""
Step 1 of the DBSCAN parameter sweep with the Euclidean distance: k-distance graphs, to choose the
range of eps (no clustering is done here).

Same distance as Ward (plot_dendrograms.py): Euclidean distance between the STL trend curves centred
in time (each pixel minus its own mean), in m3/m3, so shape AND amplitude are compared. The eps of
the correlation distance (1 - r) cannot be reused, because the scale is different.

Input: STL trend (windows TREND_WINDOWS_YEARS) of the 1000 pixels of the Iberia mask, ERA5-Land and
CCI separately, without lat/lon.
Output: figures\\clustering\\01_k_distance\\k_distance_euclidean_k{5,10,20}.png (one line per window)
It prints the 5th, 50th and 95th percentiles of each k-distance curve.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_k_distance_euclidean.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.hierarchical import centred_curves  # noqa: E402
from clustering.shape import euclidean_distance, k_distance, pixel_curves  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
K_VALUES = [5, 10, 20]       # min_samples values to try
OUT_DIR = config.FIGURES_DIR / "clustering" / "01_k_distance"
N_PIXELS = 1000              # pixels of the Iberia mask

# ---------------- steps ----------------
k_distances = {}             # k_distances[k][product label][window label] -> sorted distances
for k in K_VALUES:
    k_distances[k] = {}

for product in PRODUCTS_TO_RUN:
    label = PRODUCTS[product]["label"]
    for k in K_VALUES:
        k_distances[k][label] = {}
    for years in TREND_WINDOWS_YEARS:
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, _ = pixel_curves(trend)
        distance = euclidean_distance(centred_curves(curves))

        # Checks: every pixel of the mask, symmetric matrix, no NaN, no negative distances
        assert curves.shape == (N_PIXELS, trend.sizes["time"]), f"{product} {years}y: unexpected shape"
        assert np.allclose(distance, distance.T) and np.isfinite(distance).all() and distance.min() >= 0

        for k in K_VALUES:
            sorted_distances = k_distance(distance, k)
            k_distances[k][label][window_name(years)] = sorted_distances
            p5, p50, p95 = np.percentile(sorted_distances, [5, 50, 95])
            print(f"{product:4s} {window_name(years):8s} k={k:2d}: 5th percentile {p5:.4f}, "
                  f"median {p50:.4f}, 95th percentile {p95:.4f} m3/m3")

for k in K_VALUES:
    path = plots.plot_k_distance(k_distances[k], k,
                                 str(OUT_DIR / f"k_distance_euclidean_k{k}.png"),
                                 distance_name="euclidean")
    print("saved:", path)
