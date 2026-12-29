"""
Are the Ward groups of ERA5-Land and of CCI the same pixels?

Clustering (as in plot_ward_clusters.py): STL trend (5-year window) of the 1000 pixels of the Iberia
mask, each curve centred in time, Euclidean distance, Ward linkage, cut into 3 groups, ERA5-Land and CCI
separately. Groups numbered by size (1 = largest).

Matching (clustering/matching.py): the groups are paired by the SHAPE of their mean curves
(centroids), one-to-one, choosing the pairing with the smallest total distance. The distance between
centroids is 1 - r (correlation): the ERA5-Land trends have a larger amplitude than the CCI ones, and
the Euclidean distance would mix that difference of amplitude with the difference of shape. The
Euclidean table is printed too, to see whether it would give the same pairing. The location of the
pixels is NOT used for the matching, so the overlap of the matched groups (Jaccard index) is an
independent check.

Output: only printed tables (nothing is saved).
    - size of each group
    - distance between centroids (1 - r and Euclidean), ERA5 rows x CCI columns
    - every pairing with its total distance (best first)
    - Jaccard index of every ERA5 group with every CCI group, and of the matched pairs

Usage (from CarpetaDeTrabajo):
    python python_scripts\\06_clustering\\compare_ward_products.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from clustering.dbscan import jaccard_index, relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.matching import all_pairings, centroid_distances, group_mean_curves  # noqa: E402
from clustering.shape import pixel_curves  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
TREND_WINDOW_YEARS = 5
N_CLUSTERS = 3
MATCHING_DISTANCE = "correlation"   # used to choose the pairing
N_PIXELS = 1000


def print_table(title, table):
    """Print a table with ERA5 groups as rows and CCI groups as columns (groups numbered from 1)."""
    print(f"\n{title}")
    header = "          "
    for column in range(table.shape[1]):
        header = header + f"   CCI {column + 1}"
    print(header)
    for row in range(table.shape[0]):
        line = f"  ERA5 {row + 1} "
        for column in range(table.shape[1]):
            line = line + f"{table[row, column]:8.3f}"
        print(line)


# ---------------- 1. Ward on each product ----------------
curves = {}
labels = {}
valid_masks = {}
for product in ["era5", "cci"]:
    trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    product_curves, valid = pixel_curves(trend)
    curves[product] = centred_curves(product_curves)
    labels[product] = relabel_by_size(cut_tree(ward_linkage(curves[product]), N_CLUSTERS))
    valid_masks[product] = valid
    assert curves[product].shape[0] == N_PIXELS
    print(f"{product:4s} {window_name(TREND_WINDOW_YEARS)}: group sizes (1, 2, 3) "
          f"{np.bincount(labels[product]).tolist()}")

# Both products must list the same pixels in the same order, or the Jaccard index would be meaningless
assert np.array_equal(valid_masks["era5"], valid_masks["cci"])

# ---------------- 2. Distances between centroids ----------------
centroids_era5 = group_mean_curves(curves["era5"], labels["era5"], N_CLUSTERS)
centroids_cci = group_mean_curves(curves["cci"], labels["cci"], N_CLUSTERS)

distance_tables = {}
for distance_name in ["correlation", "euclidean"]:
    distance_tables[distance_name] = centroid_distances(centroids_era5, centroids_cci, distance_name)
print_table("Distance between centroids, 1 - r (ERA5 rows, CCI columns)", distance_tables["correlation"])
print_table("Distance between centroids, Euclidean (m3/m3)", distance_tables["euclidean"])

# ---------------- 3. One-to-one pairing ----------------
for distance_name in ["correlation", "euclidean"]:
    print(f"\nPairings by {distance_name} distance (best first); ERA5 1, 2, 3 -> CCI:")
    for total, pairing in all_pairings(distance_tables[distance_name]):
        pairing_text = ""
        for group_era5 in range(N_CLUSTERS):
            pairing_text = pairing_text + f"  {group_era5 + 1}->{pairing[group_era5] + 1}"
        print(f"    total {total:8.4f}:{pairing_text}")

best_pairing = all_pairings(distance_tables[MATCHING_DISTANCE])[0][1]

# ---------------- 4. Jaccard index ----------------
jaccard_table = np.zeros((N_CLUSTERS, N_CLUSTERS))
for group_era5 in range(N_CLUSTERS):
    for group_cci in range(N_CLUSTERS):
        jaccard_table[group_era5, group_cci] = jaccard_index(labels["era5"] == group_era5,
                                                             labels["cci"] == group_cci)
print_table("Jaccard index of every pair of groups", jaccard_table)

print(f"\nMatched pairs (by {MATCHING_DISTANCE}):")
for group_era5 in range(N_CLUSTERS):
    group_cci = best_pairing[group_era5]
    in_both = int(np.sum((labels["era5"] == group_era5) & (labels["cci"] == group_cci)))
    print(f"    ERA5 {group_era5 + 1} <-> CCI {group_cci + 1}: Jaccard {jaccard_table[group_era5, group_cci]:.3f} "
          f"({in_both} pixels in both)")
