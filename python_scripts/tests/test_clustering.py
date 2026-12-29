"""
Tests of clustering with SYNTHETIC data (they do not need the TFM files).

Run from python_scripts:   python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from clustering.dbscan import dbscan_sweep, jaccard_index  # noqa: E402
from clustering.shape import euclidean_distance  # noqa: E402


def test_euclidean_distance_matches_formula():
    curves = np.array([[0.0, 0.0, 0.0],
                       [3.0, 4.0, 0.0],
                       [1.0, 1.0, 1.0]])
    distance = euclidean_distance(curves)
    assert distance[0, 1] == 5.0
    assert np.isclose(distance[0, 2], np.sqrt(3.0))
    assert np.allclose(distance, distance.T)
    assert np.all(np.diag(distance) == 0)


def test_dbscan_sweep_two_separated_groups():
    # two tight groups of 30 points on a line, far apart, plus one isolated point
    points = np.concatenate([np.linspace(0.0, 0.29, 30), np.linspace(10.0, 10.29, 30), [50.0]])
    distance = np.abs(points[:, None] - points[None, :])
    result = dbscan_sweep(distance, [0.05, 1.0, 100.0], [5, 40], large_cluster_pixels=25)

    # min_samples = 5: eps 0.05 -> 2 groups + 1 noise; eps 100 -> everything in 1 group
    assert result["n_clusters"][0].tolist() == [2, 2, 1]
    assert result["n_large_clusters"][0].tolist() == [2, 2, 1]
    assert result["large_sizes"][(5, 0.05)] == [30, 30]
    assert np.isclose(result["noise_percentage"][0, 0], 100 / 61)
    assert np.isclose(result["largest_percentage"][0, 2], 100.0)
    # min_samples = 40 is more than a group: only noise until eps joins both groups
    assert result["n_clusters"][1].tolist() == [0, 0, 1]
    assert result["largest_percentage"][1, 0] == 0.0
    assert result["noise_percentage"][1, 0] == 100.0


def test_jaccard_index():
    a = np.array([True, True, True, False, False])
    b = np.array([False, True, True, True, False])
    assert np.isclose(jaccard_index(a, b), 2 / 4)
    assert jaccard_index(a, a) == 1.0
    assert jaccard_index(a, ~a) == 0.0


def test_group_mean_curves_and_pairing():
    from clustering.matching import all_pairings, centroid_distances, group_mean_curves

    time = np.linspace(0.0, 1.0, 20)
    shapes = [time, -time, np.sin(2 * np.pi * time)]
    # clustering A: groups 0, 1, 2 have shapes 0, 1, 2; clustering B: the same shapes, in another
    # order (B0 = shape 2, B1 = shape 0, B2 = shape 1) and with half the amplitude
    curves_a = np.array([shapes[0], shapes[0], shapes[1], shapes[2], shapes[2]])
    labels_a = np.array([0, 0, 1, 2, 2])
    curves_b = 0.5 * np.array([shapes[2], shapes[0], shapes[1]])
    labels_b = np.array([0, 1, 2])

    centroids_a = group_mean_curves(curves_a, labels_a, 3)
    centroids_b = group_mean_curves(curves_b, labels_b, 3)
    assert np.allclose(centroids_a[0], shapes[0])

    distances = centroid_distances(centroids_a, centroids_b, "correlation")
    assert np.isclose(distances[0, 1], 0.0)          # same shape, different amplitude
    assert np.isclose(distances[0, 2], 2.0)          # opposite shape (r = -1)

    pairings = all_pairings(distances)
    assert len(pairings) == 6
    assert pairings[0][1] == [1, 2, 0]               # A0 -> B1, A1 -> B2, A2 -> B0
    assert np.isclose(pairings[0][0], 0.0)
