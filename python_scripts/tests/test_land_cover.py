"""
Tests of land_cover with SYNTHETIC data (they do not need the TFM files).

Run from python_scripts:   python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

# Let Python find the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from land_cover.change import group_change  # noqa: E402
from land_cover.data import mask_percentages, mask_pixel_of_points, percentage_table  # noqa: E402
from land_cover.fractions import dominant_group, group_fractions, pixel_fractions  # noqa: E402

# A 2 x 3 mask of 0.25 deg pixels; latitude descending, as in the real mask
MASK = np.array([[True, False, True],
                 [True, True, False]])
LAT = np.array([10.125, 9.875])
LON = np.array([0.125, 0.375, 0.625])


def test_mask_pixel_of_points_centres_edges_and_outside():
    # centre of every pixel: its flat index if it is in the mask, -1 otherwise
    lat_points, lon_points = np.meshgrid(LAT, LON, indexing="ij")
    pixel = mask_pixel_of_points(lat_points, lon_points, MASK, LAT, LON)
    assert pixel.tolist() == [[0, -1, 2], [3, 4, -1]]

    # points near the corners of a pixel stay in that pixel
    near_corners = mask_pixel_of_points(np.array([10.249, 10.001]), np.array([0.001, 0.249]), MASK, LAT, LON)
    assert near_corners.tolist() == [0, 0]

    # points outside the grid
    outside = mask_pixel_of_points(np.array([10.3, 9.7, 10.0]), np.array([0.1, 0.1, -0.1]), MASK, LAT, LON)
    assert outside.tolist() == [-1, -1, -1]


def test_pixel_fractions_exclude_sea_and_no_data():
    n_pixels = MASK.size
    class_area = np.zeros((n_pixels, 256))
    class_area[0, 10] = 3.0
    class_area[0, 20] = 1.0
    class_area[3, 20] = 2.0
    sea_area = np.zeros(n_pixels)
    sea_area[0] = 4.0
    no_data_area = np.zeros(n_pixels)
    no_data_area[3] = 2.0

    class_fraction, sea_fraction, no_data_fraction = pixel_fractions(
        class_area, sea_area, no_data_area, [10, 20], 2, 3)

    # pixel 0: 3 of class 10 and 1 of class 20 over 4 of land -> 0.75 and 0.25; sea 4 of 8 mapped
    assert class_fraction[:, 0, 0].tolist() == [0.75, 0.25]
    assert sea_fraction[0, 0] == 0.5
    # pixel 3 (row 1, column 0): only class 20 on land; half of the mapped area has no data
    assert class_fraction[:, 1, 0].tolist() == [0.0, 1.0]
    assert no_data_fraction[1, 0] == 0.5
    # pixels with no land area are NaN
    assert np.all(np.isnan(class_fraction[:, 0, 1]))
    assert np.isnan(sea_fraction[0, 1])


def test_group_fractions_sum_classes_and_keep_nan():
    class_codes = [10, 11, 20]
    class_fraction = np.array([[[0.5, np.nan]], [[0.2, np.nan]], [[0.3, np.nan]]])   # 3 classes, 1 x 2 pixels
    groups = [("rainfed", [10, 11]), ("irrigated", [20])]
    result = group_fractions(class_fraction, class_codes, groups)
    assert result[:, 0, 0] == pytest.approx([0.7, 0.3])
    assert np.all(np.isnan(result[:, 0, 1]))


def test_group_fractions_rejects_lost_or_repeated_classes():
    class_fraction = np.array([[[0.6]], [[0.4]]])
    with pytest.raises(ValueError, match="in no group"):
        group_fractions(class_fraction, [10, 20], [("rainfed", [10])])
    with pytest.raises(ValueError, match="more than one group"):
        group_fractions(class_fraction, [10, 20], [("a", [10, 20]), ("b", [20])])
    # a class that is absent (fraction 0) may be left without a group
    result = group_fractions(np.array([[[1.0]], [[0.0]]]), [10, 20], [("rainfed", [10])])
    assert result[0, 0, 0] == 1.0


def test_dominant_group_largest_fraction_and_nan():
    group_fraction = np.array([[[0.2, 0.6, np.nan]],
                               [[0.8, 0.4, np.nan]]])
    dominant_index, dominant_fraction = dominant_group(group_fraction)
    assert dominant_index[0, :2].tolist() == [1, 0]
    assert dominant_fraction[0, :2].tolist() == [0.8, 0.6]
    assert np.isnan(dominant_index[0, 2]) and np.isnan(dominant_fraction[0, 2])


def test_group_change_net_change_and_nan():
    # 3 groups, 1 x 3 pixels
    before = np.array([[[0.6, 0.5, np.nan]],
                       [[0.3, 0.5, np.nan]],
                       [[0.1, 0.0, np.nan]]])
    after = np.array([[[0.52, 0.5, 0.2]],
                      [[0.38, 0.5, 0.8]],
                      [[0.10, 0.0, 0.0]]])
    net_change, group_difference = group_change(before, after)
    # pixel 0: 8 % goes from group 0 to group 1 -> net change 0.08 (not 0.16)
    assert net_change[0, 0] == pytest.approx(0.08)
    assert group_difference[:, 0, 0] == pytest.approx([-0.08, 0.08, 0.0])
    # pixel 1: no change
    assert net_change[0, 1] == 0.0
    # pixel 2: no data in the first year -> NaN
    assert np.isnan(net_change[0, 2])
    assert np.all(np.isnan(group_difference[:, 0, 2]))


def test_percentage_table_and_mask_summary():
    area_by_value = np.zeros(256)
    area_by_value[11] = 3.0
    area_by_value[20] = 1.0
    table = percentage_table(area_by_value)
    assert table == [(11, 75.0), (20, 25.0)]

    class_area = np.zeros((2, 256))
    class_area[0, 11] = 3.0
    class_area[1, 20] = 1.0
    table, summary = mask_percentages(class_area, np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    assert table == [(11, 75.0), (20, 25.0)]
    assert summary["sea excluded"] == pytest.approx(20.0)
    assert summary["no data excluded"] == 0.0
