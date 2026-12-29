"""Synthetic tests for soil/soilgrids.py (no internet and no TFM data needed)."""
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

sys.path.append(str(Path(__file__).resolve().parents[1]))
from soil.aggregate import mean_by_grid_cell  # noqa: E402
from soil.soilgrids import tile_is_readable, tiles_in_window  # noqa: E402

VRT_TEXT = """<VRTDataset rasterXSize="900" rasterYSize="900">
  <VRTRasterBand dataType="Int16" band="1">
    <ComplexSource>
      <SourceFilename relativeToVRT="1">./layer/tile_a.tif</SourceFilename>
      <DstRect xOff="0" yOff="0" xSize="450" ySize="450" />
    </ComplexSource>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">./layer/tile_b.tif</SourceFilename>
      <DstRect xOff="450" yOff="0" xSize="450" ySize="450" />
    </ComplexSource>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">./layer/tile_c.tif</SourceFilename>
      <DstRect xOff="0" yOff="450" xSize="450" ySize="450" />
    </ComplexSource>
  </VRTRasterBand>
</VRTDataset>
"""


def test_tiles_in_window_selects_only_overlapping_tiles(tmp_path):
    vrt_path = tmp_path / "layer.vrt"
    vrt_path.write_text(VRT_TEXT)

    # A window inside tile_a only
    tiles = tiles_in_window(vrt_path, Window(10, 10, 100, 100))
    assert tiles == ["./layer/tile_a.tif"]

    # A window that crosses the vertical edge between tile_a and tile_b
    tiles = tiles_in_window(vrt_path, Window(400, 10, 100, 100))
    assert tiles == ["./layer/tile_a.tif", "./layer/tile_b.tif"]

    # A window that touches tile_b only at its edge (col 450 is the first column of tile_b)
    tiles = tiles_in_window(vrt_path, Window(350, 10, 100, 100))
    assert tiles == ["./layer/tile_a.tif"]

    # A window over the three tiles
    tiles = tiles_in_window(vrt_path, Window(400, 400, 100, 100))
    assert tiles == ["./layer/tile_a.tif", "./layer/tile_b.tif", "./layer/tile_c.tif"]


def test_tile_is_readable(tmp_path):
    good_path = tmp_path / "good.tif"
    with rasterio.open(good_path, "w", driver="GTiff", width=4, height=4, count=1, dtype="int16",
                       transform=from_origin(0, 4, 1, 1)) as tile:
        tile.write(np.ones((4, 4), dtype="int16"), 1)
    assert tile_is_readable(good_path)

    broken_path = tmp_path / "broken.tif"
    broken_path.write_bytes(good_path.read_bytes()[:50])
    assert not tile_is_readable(broken_path)


def test_mean_by_grid_cell(tmp_path):
    # Fine raster in lat-lon: 0.125 deg cells, 4 x 4, from 44.0 N / 9.5 W. Each 0.25 deg grid cell
    # contains 2 x 2 fine cells.
    values = np.array([[10, 20, 100, 100],
                       [30, 40, 100, -32768],
                       [1, 1, 5, 7],
                       [1, 1, -32768, -32768]], dtype="int16")
    path = tmp_path / "fine.tif"
    with rasterio.open(path, "w", driver="GTiff", width=4, height=4, count=1, dtype="int16",
                       crs="EPSG:4326", transform=from_origin(-9.5, 44.0, 0.125, 0.125),
                       nodata=-32768) as raster:
        raster.write(values, 1)

    result = mean_by_grid_cell(path, lat_north=44.0, lon_west=-9.5, step_degrees=0.25,
                               n_lat=2, n_lon=2, rows_per_block=3)
    expected_mean = np.array([[25.0, 100.0], [1.0, 6.0]])
    assert np.allclose(result["mean"], expected_mean)
    assert np.allclose(result["n_valid"], [[4, 3], [4, 2]])
    assert np.allclose(result["n_all"], [[4, 4], [4, 4]])
    assert np.isclose(result["std"][0, 0], np.std([10, 20, 30, 40]))
    assert np.isclose(result["std"][0, 1], 0.0)


def test_tercile_labels_inside_each_group():
    from soil.texture import tercile_labels
    # Group 0: values 1..6; group 1: values 10..60 (terciles must be computed apart)
    values = np.array([1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60], dtype=float)
    groups = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    labels, edges = tercile_labels(values, groups)
    assert labels.tolist() == [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
    assert np.bincount(labels[groups == 1]).tolist() == [2, 2, 2]
    assert edges[0][0] < edges[0][1] < edges[1][0]
