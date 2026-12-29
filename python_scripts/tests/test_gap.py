"""
Tests of the gap statistic with SYNTHETIC data (they do not need the TFM files).

Run from python_scripts:   python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from clustering.gap import gap_statistic, pca_box_reference, within_cluster_dispersion  # noqa: E402


def test_within_cluster_dispersion():
    points = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0], [10.0, 12.0]])
    labels = np.array([0, 0, 1, 1])
    # each group: two points at distance 2, each at distance 1 from the mean -> 1 + 1 per group
    assert np.isclose(within_cluster_dispersion(points, labels), 4.0)


def test_reference_keeps_size_and_box():
    random_generator = np.random.default_rng(0)
    points = random_generator.normal(size=(200, 5)) * np.array([5.0, 1.0, 0.1, 0.1, 0.1])
    reference = pca_box_reference(points, random_generator)
    assert reference.shape == points.shape
    # the reference keeps the elongated shape: most of its variance along the first column
    assert reference[:, 0].var() > 10 * reference[:, 1:].var(axis=0).max()


def test_gap_two_separated_groups():
    random_generator = np.random.default_rng(1)
    group_a = random_generator.normal(0.0, 1.0, size=(50, 3))
    group_b = random_generator.normal(10.0, 1.0, size=(50, 3))
    result = gap_statistic(np.vstack([group_a, group_b]), max_k=6, n_references=20, seed=0)
    assert result["best_k"] == 2


def test_gap_no_groups():
    random_generator = np.random.default_rng(2)
    points = random_generator.uniform(0.0, 1.0, size=(100, 2))
    result = gap_statistic(points, max_k=6, n_references=20, seed=0)
    assert result["best_k"] == 1
