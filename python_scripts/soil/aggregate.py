"""
Aggregation of a fine raster (e.g. SoilGrids, 250 m cells in its own projection) to the 0.25 deg
analysis grid.

Rule (the same as for land cover): a fine cell belongs to the 0.25 deg pixel where its CENTRE falls.
For each pixel the function returns the mean and the standard deviation of the fine cells with data,
and how many fine cells there are (with and without data).

The mean is a simple mean of the fine cells. That is an area-weighted mean only if the fine cells all
have the same area, which is true for SoilGrids (its Homolosine projection keeps areas).
"""
import numpy as np
import rasterio
from pyproj import Transformer


def mean_by_grid_cell(raster_path, lat_north, lon_west, step_degrees, n_lat, n_lon, rows_per_block=500):
    """
    Mean, standard deviation and number of fine cells of a raster, per cell of a regular lat-lon grid.

    The grid starts at the north-west corner (`lat_north`, `lon_west`), with `n_lat` rows going south
    and `n_lon` columns going east, of `step_degrees` each. The raster is read in blocks of rows to
    keep memory low; the centre of each fine cell is turned into longitude-latitude with pyproj.

    Returns a dictionary of (n_lat, n_lon) arrays:
        mean, std          of the fine cells with data (NaN where there are none), raw units
        n_valid            number of fine cells with data
        n_all              number of fine cells (with or without data) whose centre falls in the cell
    """
    sum_values = np.zeros(n_lat * n_lon)
    sum_squares = np.zeros(n_lat * n_lon)
    n_valid = np.zeros(n_lat * n_lon)
    n_all = np.zeros(n_lat * n_lon)

    with rasterio.open(raster_path) as raster:
        to_lon_lat = Transformer.from_crs(raster.crs.to_wkt(), "EPSG:4326", always_xy=True)
        transform = raster.transform
        nodata = raster.nodata
        # x of the centre of every column (the same for all rows)
        columns = np.arange(raster.width)
        x_centres = transform.c + (columns + 0.5) * transform.a

        for first_row in range(0, raster.height, rows_per_block):
            n_rows = min(rows_per_block, raster.height - first_row)
            window = rasterio.windows.Window(0, first_row, raster.width, n_rows)
            values = raster.read(1, window=window).astype("float64")

            # Centres of the fine cells of this block, in longitude and latitude
            rows = np.arange(first_row, first_row + n_rows)
            y_centres = transform.f + (rows + 0.5) * transform.e
            x_grid, y_grid = np.meshgrid(x_centres, y_centres)
            lon, lat = to_lon_lat.transform(x_grid, y_grid)

            # Grid cell of each fine cell; fine cells outside the grid are dropped
            row_index = np.floor((lat_north - lat) / step_degrees).astype("int64")
            col_index = np.floor((lon - lon_west) / step_degrees).astype("int64")
            inside = (row_index >= 0) & (row_index < n_lat) & (col_index >= 0) & (col_index < n_lon)
            inside = inside & np.isfinite(lon) & np.isfinite(lat)
            cell = row_index[inside] * n_lon + col_index[inside]
            block_values = values[inside]
            if nodata is None:
                has_data = np.isfinite(block_values)
            else:
                has_data = (block_values != nodata) & np.isfinite(block_values)

            n_all += np.bincount(cell, minlength=n_lat * n_lon)
            n_valid += np.bincount(cell[has_data], minlength=n_lat * n_lon)
            sum_values += np.bincount(cell[has_data], weights=block_values[has_data], minlength=n_lat * n_lon)
            sum_squares += np.bincount(cell[has_data], weights=block_values[has_data] ** 2,
                                       minlength=n_lat * n_lon)

    mean = np.full(n_lat * n_lon, np.nan)
    std = np.full(n_lat * n_lon, np.nan)
    with_data = n_valid > 0
    mean[with_data] = sum_values[with_data] / n_valid[with_data]
    variance = sum_squares[with_data] / n_valid[with_data] - mean[with_data] ** 2
    std[with_data] = np.sqrt(np.maximum(variance, 0.0))   # tiny negatives come from rounding

    result = {}
    result["mean"] = mean.reshape(n_lat, n_lon)
    result["std"] = std.reshape(n_lat, n_lon)
    result["n_valid"] = n_valid.reshape(n_lat, n_lon)
    result["n_all"] = n_all.reshape(n_lat, n_lon)
    return result
