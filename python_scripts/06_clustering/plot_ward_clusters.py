"""
Step 2 of the hierarchical clustering: cut the Ward tree into a number of groups and show them.

Clustering input (as in plot_dendrograms.py): STL trend of the 1000 pixels of the Iberia mask, each
curve centred in time, Euclidean distance, Ward linkage, ERA5-Land and CCI separately. Groups are
numbered by size (1 = largest).

For each window, one figure (top: cluster map and Theil-Sen slope map of each product; below: one
panel per group with all its pixel curves and the group mean), with the curves centred in time,
which is exactly what the clustering compared. (The figures with the curves as they are, in m3/m3,
were dropped on 29-oct-2026: the level hides the shape and they were not useful.)
Output (only figures; the labels are not saved):
    figures\\clustering\\04_hierarchical\\ward_<k>clusters_<N>y_centred.png
It prints the size of each group and the figures saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\plot_ward_clusters.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering import plots  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402
from stl_tools.slopes import slope_map  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
N_CLUSTERS = 3            # number of groups the tree is cut into
OUT_DIR = config.FIGURES_DIR / "clustering" / "04_hierarchical"

# ---------------- 1. Clustering of every product and window ----------------
results = {}   # results[(years, product)] -> curves, labels, map of groups and slope map
for years in TREND_WINDOWS_YEARS:
    for product in PRODUCTS_TO_RUN:
        trend = load_stl_cube(stl_result_path(product, years))["trend"]
        curves, valid = pixel_curves(trend)
        curves_centred = centred_curves(curves)
        labels = relabel_by_size(cut_tree(ward_linkage(curves_centred), N_CLUSTERS))
        assert len(labels) == valid.sum() and set(labels) == set(range(N_CLUSTERS))

        results[(years, product)] = {
            "curves_centred": curves_centred,
            "labels": labels,
            "cluster_map": values_to_map(labels, valid),
            "slope": slope_map(trend, "theilsen").values,
        }
        time = trend["time"].values
        lat = trend["lat"].values
        lon = trend["lon"].values
        print(f"{product:4s} {window_name(years):8s}: cluster sizes {np.bincount(labels).tolist()}")

# Same colour scale for all slope maps
all_slopes = []
for key in results:
    all_slopes.append(results[key]["slope"])
slope_limit = float(np.nanpercentile(np.abs(np.stack(all_slopes)), 98))

# ---------------- 2. Figures with the centred curves ----------------
curve_label = "STL trend − pixel mean (m³ m⁻³)"
for years in TREND_WINDOWS_YEARS:
    products = {}
    for product in PRODUCTS_TO_RUN:
        result = results[(years, product)]
        products[PRODUCTS[product]["label"]] = {
            "clusters": result["cluster_map"],
            "slope": result["slope"],
            "curves": result["curves_centred"],
            "labels": result["labels"],
        }

    title = (f"Ward clustering of the centred STL trend ({window_name(years)} window), "
             f"{N_CLUSTERS} clusters; curves centred")
    path = plots.plot_cluster_summary(products, time, lat, lon, slope_limit, curve_label, title,
                                      str(OUT_DIR / f"ward_{N_CLUSTERS}clusters_{years}y_centred.png"))
    print("saved:", path)
