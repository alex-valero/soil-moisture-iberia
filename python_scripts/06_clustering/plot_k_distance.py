"""
Step 1 of the DBSCAN clustering: k-distance graphs, to choose eps (no clustering is done here).

Input: STL trend of the 1000 pixels of the Iberia mask (stl_results/{era5,cci}_monthly_stl_{1,3,5,7}y.nc),
ERA5-Land and CCI separately. Optionally the signal common to all pixels is removed first ("subtract"
or "regress", see clustering/shape.py). Distance between two pixels: 1 - r (only the SHAPE is compared).

Output: one figure per method and min_samples value (k = 5, 10, 20); one panel per product, one line
per window:
    figures\\clustering\\01_k_distance\\k_distance_k{5,10,20}.png            (none)
    figures\\clustering\\01_k_distance\\k_distance_<method>_k{5,10,20}.png   (others)
It prints only the figures saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_k_distance.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.shape import correlation_distance, k_distance, pixel_curves, remove_common_signal  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
K_VALUES = [5, 10, 20]                               # min_samples values to try
COMMON_SIGNAL = ["none", "subtract", "regress"]      # what to remove before comparing shapes
OUT_DIR = config.FIGURES_DIR / "clustering" / "01_k_distance"
N_PIXELS = 1000                                      # pixels of the Iberia mask
VARIANT_LABEL = {"none": "", "subtract": "Iberia mean curve subtracted",
                 "regress": "common signal removed by regression (beta_i)"}

# ---------------- steps ----------------
for method in COMMON_SIGNAL:
    # k_distances[k][product label][window label] -> sorted distances
    k_distances = {}
    for k in K_VALUES:
        k_distances[k] = {}
    for product in PRODUCTS_TO_RUN:
        label = PRODUCTS[product]["label"]
        for k in K_VALUES:
            k_distances[k][label] = {}
        for years in TREND_WINDOWS_YEARS:
            trend = load_stl_cube(stl_result_path(product, years))["trend"]
            curves, _ = pixel_curves(trend)
            own_part, _, _ = remove_common_signal(curves, method)
            distance = correlation_distance(own_part)

            # Checks: every pixel of the mask, symmetric matrix, distances in [0, 2], no NaN
            assert own_part.shape == (N_PIXELS, trend.sizes["time"]), f"{product} {years}y: unexpected shape"
            assert np.allclose(distance, distance.T) and np.isfinite(distance).all()
            assert distance.min() >= 0 and distance.max() <= 2

            for k in K_VALUES:
                k_distances[k][label][window_name(years)] = k_distance(distance, k)

    for k in K_VALUES:
        if method == "none":
            file_name = f"k_distance_k{k}.png"
        else:
            file_name = f"k_distance_{method}_k{k}.png"
        path = plots.plot_k_distance(k_distances[k], k, str(OUT_DIR / file_name), variant=VARIANT_LABEL[method])
        print("saved:", path)
