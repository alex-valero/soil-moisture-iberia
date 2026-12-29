"""
Number of groups of the Ward clustering chosen with the gap statistic (Tibshirani, Walther and Hastie
2001), instead of fixing it by hand (plot_ward_clusters.py uses N_CLUSTERS = 3). k = 1 ("no groups")
is a possible answer.

Clustering input (as in plot_dendrograms.py and plot_ward_clusters.py): STL trend of the 1000 pixels of
the Iberia mask, each curve centred in time, Euclidean distance, Ward linkage, ERA5-Land and CCI
separately, without lat/lon. Reference data: uniform over a box aligned with the principal components
(method (b) of the paper); see clustering/gap.py.

Settings that are OUR choice (the paper does not fix them): B = N_REFERENCES, the range of k
(1 .. MAX_K), the random seed and the 5-year window.

Output (only the figure):
    figures\clustering\04_hierarchical\gap_statistic_<N>y.png
It prints, for each product, log(W_k), the mean log(W*_k) of the reference, Gap(k), s_k and the chosen k.

Usage (from CarpetaDeTrabajo):
    python python_scripts\06_clustering\plot_gap_statistic.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.gap import gap_statistic  # noqa: E402
from clustering.hierarchical import centred_curves  # noqa: E402
from clustering.shape import pixel_curves  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
MAX_K = 10                # k = 1 .. 10
N_REFERENCES = 100        # B: number of reference data sets without groups
SEED = 0                  # start of the random generator (same seed, same result)
N_PIXELS = 1000           # pixels of the Iberia mask
OUT_DIR = config.FIGURES_DIR / "clustering" / "04_hierarchical"

# ---------------- steps ----------------
for trend_window_years in TREND_WINDOWS_YEARS:
    results = {}
    for product in PRODUCTS_TO_RUN:
        trend = load_stl_cube(stl_result_path(product, trend_window_years))["trend"]
        curves, _ = pixel_curves(trend)
        curves = centred_curves(curves)

        # Checks: every pixel of the mask, no NaN, each curve with zero mean in time
        assert curves.shape == (N_PIXELS, trend.sizes["time"]) and np.isfinite(curves).all()
        assert np.allclose(curves.mean(axis=1), 0.0)

        result = gap_statistic(curves, MAX_K, N_REFERENCES, SEED)
        results[PRODUCTS[product]["label"]] = result

        print(f"\n{product} {window_name(trend_window_years)} (B = {N_REFERENCES}, seed {SEED})")
        print("     k    log(W_k)   ref log(W*_k)     Gap(k)       s_k")
        for i in range(MAX_K):
            print(f"    {result['k'][i]:2d} {result['log_w'][i]:11.4f} {result['log_w_reference'][i]:15.4f} "
                  f"{result['gap'][i]:10.4f} {result['s'][i]:9.4f}")
        print(f"    chosen k (smallest k with Gap(k) >= Gap(k+1) - s_(k+1)): {result['best_k']}")

    title = (f"Gap statistic of the Ward clustering of the centred STL trend ({window_name(trend_window_years)} window), "
             f"B = {N_REFERENCES} reference sets (uniform, principal-component box)")
    out_path = OUT_DIR / f"gap_statistic_{trend_window_years}y.png"
    print("\nsaved:", plots.plot_gap_statistic(results, title, str(out_path)))
