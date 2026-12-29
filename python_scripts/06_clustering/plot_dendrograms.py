"""
Step 1 of the hierarchical clustering: Ward dendrograms, to decide where to cut (no groups are made here).

Input: STL trend of the 1000 pixels of the Iberia mask (stl_results/{era5,cci}_monthly_stl_{1,3,5,7}y.nc),
ERA5-Land and CCI separately. Each curve is centred in time (level removed, amplitude kept), the
distance is Euclidean (m3/m3) and the linkage Ward (see clustering/hierarchical.py). No lat/lon.

Output (only the figure; the trees are not saved):
    figures\\clustering\\04_hierarchical\\dendrograms_ward.png
Only the last 30 merges of each tree are drawn. It prints only the figure saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_dendrograms.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.hierarchical import centred_curves, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
LAST_MERGES = 30          # merges drawn at the top of each tree
N_PIXELS = 1000           # pixels of the Iberia mask
OUT_PATH = config.FIGURES_DIR / "clustering" / "04_hierarchical" / "dendrograms_ward.png"

# ---------------- steps ----------------
trees = {}    # trees[product label][window label] -> Ward tree (scipy linkage matrix)
for product in PRODUCTS_TO_RUN:
    label = PRODUCTS[product]["label"]
    trees[label] = {}
    for years in TREND_WINDOWS_YEARS:
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, _ = pixel_curves(trend)
        curves = centred_curves(curves)

        # Checks: every pixel of the mask, no NaN, each curve with zero mean in time
        assert curves.shape == (N_PIXELS, trend.sizes["time"]) and np.isfinite(curves).all()
        assert np.allclose(curves.mean(axis=1), 0.0)

        trees[label][window_name(years)] = ward_linkage(curves)

title = f"Ward dendrograms of the centred STL trend curves (Euclidean, m³ m⁻³); last {LAST_MERGES} merges"
print("saved:", plots.plot_dendrograms(trees, LAST_MERGES, title, str(OUT_PATH)))
