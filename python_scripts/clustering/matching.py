"""
Match the groups of two clusterings of the same pixels (for example Ward on ERA5-Land and Ward on CCI)
by the shape of their mean curves, not by where the pixels are. This way the overlap of the matched
groups (Jaccard index, in dbscan.py) is not used to make the matching.

Steps:
  1. The centroid of a group = its mean curve.
  2. The distance between every centroid of clustering A and every centroid of clustering B.
  3. Each group of A gets exactly one group of B (one-to-one): every possible pairing is tried and the
     one with the smallest total distance is kept.
"""
from itertools import permutations

import numpy as np


def group_mean_curves(curves, labels, n_groups):
    """Mean curve of each group (rows of `curves` with label 0 .. n_groups - 1). One row per group."""
    centroids = np.zeros((n_groups, curves.shape[1]))
    for group in range(n_groups):
        members = labels == group
        if not members.any():
            raise ValueError(f"group {group} has no pixels")
        centroids[group] = curves[members].mean(axis=0)
    return centroids


def centroid_distances(centroids_a, centroids_b, distance_name):
    """
    Table of distances: row i = centroid i of A, column j = centroid j of B.
    distance_name: "correlation" (1 - Pearson r, only the shape) or "euclidean" (shape and amplitude).
    """
    n_a = centroids_a.shape[0]
    n_b = centroids_b.shape[0]
    distances = np.zeros((n_a, n_b))
    for i in range(n_a):
        for j in range(n_b):
            if distance_name == "correlation":
                r = np.corrcoef(centroids_a[i], centroids_b[j])[0, 1]
                distances[i, j] = 1.0 - r
            elif distance_name == "euclidean":
                distances[i, j] = np.sqrt(np.sum((centroids_a[i] - centroids_b[j]) ** 2))
            else:
                raise ValueError(f"unknown distance: {distance_name}")
    return distances


def all_pairings(distances):
    """
    Every one-to-one pairing of the groups of A (rows) with the groups of B (columns), with its total
    distance, from the best (smallest total) to the worst. Needs as many groups in A as in B.
    Each pairing is a list: pairing[i] = group of B matched with group i of A.
    """
    n_groups = distances.shape[0]
    if distances.shape[1] != n_groups:
        raise ValueError("both clusterings need the same number of groups")

    pairings = []
    for order in permutations(range(n_groups)):
        total = 0.0
        for group_a in range(n_groups):
            total = total + distances[group_a, order[group_a]]
        pairings.append((total, list(order)))

    pairings.sort()
    return pairings
