"""
DBSCAN on a precomputed distance matrix (e.g. the shape distance 1 - r of clustering/shape.py).

scikit-learn convention: min_samples counts the point itself; a point is a core point when at least
min_samples points (itself included) are at distance <= eps. Label -1 = noise (no cluster).
"""
import numpy as np
from sklearn.cluster import DBSCAN


def dbscan_labels(distance, eps, min_samples):
    """Cluster label of each pixel (0, 1, ...; -1 = noise), from its (n, n) distance matrix."""
    model = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
    return model.fit_predict(distance)


def relabel_by_size(labels):
    """Renumber the clusters so that 0 is the largest, 1 the second largest...; noise stays -1."""
    cluster_ids, sizes = np.unique(labels[labels >= 0], return_counts=True)
    order = np.argsort(-sizes, kind="stable")          # largest first (ties keep their order)

    new_labels = np.full(len(labels), -1)
    for new_id in range(len(order)):
        old_id = cluster_ids[order[new_id]]
        new_labels[labels == old_id] = new_id
    return new_labels


def dbscan_sweep(distance, eps_values, min_samples_values, large_cluster_pixels):
    """
    DBSCAN for every combination of eps and min_samples, on one (n, n) distance matrix.
    A cluster is "large" if it has at least large_cluster_pixels pixels.
    Returns a dict of (len(min_samples_values), len(eps_values)) arrays:
        n_clusters          number of clusters (any size)
        n_large_clusters    number of clusters with >= large_cluster_pixels pixels
        largest_percentage  % of the pixels in the largest cluster (0 if there is no cluster)
        noise_percentage    % of the pixels labelled as noise
    and "large_sizes": {(min_samples, eps): sizes of the large clusters, largest first}.
    """
    n_pixels = distance.shape[0]
    shape = (len(min_samples_values), len(eps_values))
    result = {
        "n_clusters": np.zeros(shape, dtype=int),
        "n_large_clusters": np.zeros(shape, dtype=int),
        "largest_percentage": np.zeros(shape),
        "noise_percentage": np.zeros(shape),
        "large_sizes": {},
    }
    for i in range(len(min_samples_values)):
        for j in range(len(eps_values)):
            labels = dbscan_labels(distance, eps_values[j], min_samples_values[i])
            if (labels >= 0).any():
                sizes = np.sort(np.bincount(labels[labels >= 0]))[::-1]
            else:
                sizes = np.array([], dtype=int)
            large_sizes = []
            for size in sizes:
                if size >= large_cluster_pixels:
                    large_sizes.append(int(size))

            result["n_clusters"][i, j] = len(sizes)
            result["n_large_clusters"][i, j] = len(large_sizes)
            if len(sizes) > 0:
                result["largest_percentage"][i, j] = 100 * sizes[0] / n_pixels
            result["noise_percentage"][i, j] = 100 * np.sum(labels == -1) / n_pixels
            result["large_sizes"][(min_samples_values[i], eps_values[j])] = large_sizes
    return result


def jaccard_index(members_a, members_b):
    """
    Overlap of two groups of pixels, given as True/False arrays of the same length:
    pixels in both / pixels in at least one (1 = the same pixels, 0 = no pixel in common).
    """
    in_both = np.sum(members_a & members_b)
    in_any = np.sum(members_a | members_b)
    if in_any == 0:
        raise ValueError("both groups are empty")
    return in_both / in_any
