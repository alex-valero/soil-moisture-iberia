"""
Maps of beta: how strongly each pixel's STL trend follows the signal common to all pixels.

For each product and window, m(t) is the plain mean of the STL trend of the 1000 pixels, and
x_i - mean(x_i) = beta_i (m - mean(m)) + d_i is fitted by least squares (clustering/shape.py,
remove_common_signal with "regress"). beta = 1: the pixel follows the Iberia mean curve with the
average strength; > 1 amplifies it; < 1 damps it; < 0 goes against it.

Check: the correlation of each d_i with m must be 0 (d_i is the part not related to the common signal).
Output (only the figure): figures\\clustering\\03_common_signal\\beta_maps.png
It prints the check, the colour range and the figure saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_common_signal.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.shape import pixel_curves, remove_common_signal, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
OUT_PATH = config.FIGURES_DIR / "clustering" / "03_common_signal" / "beta_maps.png"

# ---------------- steps ----------------
beta_maps = {}          # beta_maps[product label][window label] -> (lat, lon) map
largest_correlation = 0.0
for product in PRODUCTS_TO_RUN:
    label = PRODUCTS[product]["label"]
    beta_maps[label] = {}
    for years in TREND_WINDOWS_YEARS:
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, valid = pixel_curves(trend)
        own_part, common, beta = remove_common_signal(curves, "regress")

        # Check: each own part must be uncorrelated with the common signal
        common_centred = common - common.mean()
        correlation = (own_part @ common_centred) / (np.linalg.norm(own_part, axis=1) * np.linalg.norm(common_centred))
        largest_correlation = max(largest_correlation, float(np.max(np.abs(correlation))))

        beta_maps[label][window_name(years)] = values_to_map(beta, valid)
        lat = trend["lat"].values
        lon = trend["lon"].values

# Colour range centred at beta = 1: 98th percentile of |beta - 1| over all maps
all_beta = []
for label in beta_maps:
    for window in beta_maps[label]:
        values = beta_maps[label][window]
        all_beta.append(values[np.isfinite(values)])
all_beta = np.concatenate(all_beta)
half_range = float(np.percentile(np.abs(all_beta - 1), 98))

print(f"check: max |corr(d_i, m)| over all pixels, products and windows = {largest_correlation:.1e} (must be ~0)")
print(f"colour range: beta in [{1 - half_range:.2f}, {1 + half_range:.2f}] (98th percentile of |beta - 1|)")
print("saved:", plots.plot_beta_maps(beta_maps, lat, lon, half_range, str(OUT_PATH)))
