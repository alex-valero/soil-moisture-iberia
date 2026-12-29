"""
Saving, checking and reading the STL decomposition of ALL pixels.

One NetCDF file per product and trend window, in Data/SM/processed/stl_results/:
    era5_monthly_stl_5y.nc     cci_monthly_stl_5y.nc     (and likewise for 1y, 3y and 7y)

Variables (time, lat, lon), in the units of the original series (m3/m3):
    trend     trend
    seasonal  seasonal cycle (periodic: the same every year)
    resid     residual       (trend + seasonal + residual = original monthly series)
Outside the Iberia mask there is NaN. The STL settings and the source go in the attributes.

To use a component as ROCK-PCA input (RockPCARun): var_name="trend" or "resid", time_dim="time".
"""
import os

import numpy as np
import statsmodels
import xarray as xr

import config
from .data import PRODUCTS
from .decompose import describe_settings, window_name

COMPONENTS = ["trend", "seasonal", "resid"]


def stl_result_path(product, years, folder=None):
    """Path of the result file, e.g. .../stl_results/era5_monthly_stl_5y.nc (folder: config by default)."""
    if folder is None:
        folder = config.STL_RESULTS_DIR
    return os.path.join(folder, f"{product}_monthly_stl_{years:g}y.nc")


def verify_stl_cube(ds, cube, tolerance=1e-9):
    """
    Check that the decomposition is valid: trend + seasonal + resid must reproduce the original series
    (maximum error < tolerance) and the NaN must be exactly where they are in the original (outside
    the mask). Stops with an error otherwise; does nothing if everything is fine.
    """
    cube = cube.transpose("time", "lat", "lon")
    original_nan = np.isnan(cube.values)
    for component in COMPONENTS:
        if not np.array_equal(np.isnan(ds[component].values), original_nan):
            raise ValueError("the NaN of the decomposition do not match those of the original series")

    total = ds["trend"] + ds["seasonal"] + ds["resid"]
    max_error = float(np.nanmax(np.abs(total.values - cube.values)))
    if max_error > tolerance:
        raise ValueError(f"trend + seasonal + residual does not reproduce the series (max error {max_error:.2e})")


def stl_attributes(product, years, trend_window):
    """Metadata written in each result file (STL settings, source and description)."""
    attributes = {
        "stl_params": describe_settings(trend_window),
        "window": window_name(years),
        "title": f"STL of monthly {PRODUCTS[product]['label']} 2010-2024, trend window {window_name(years)}",
        "product": product,
        "source_file": PRODUCTS[product]["file"],
        "mask": "iberia_mask (n=1000)",
        "stl_period": 12,
        "stl_seasonal": "periodic",
        "stl_trend_window_months": int(trend_window),
        "stl_trend_window_years": float(years),
        "stl_robust": 0,
        "stl_low_pass": "default",
        "implementation": f"statsmodels {statsmodels.__version__} STL; 'periodic' = ventana 10n+1, grado 0, "
                          "seasonal = mean per month, residual recomputed",
        "components": "trend + seasonal + resid = serie mensual original",
    }
    return attributes


def save_stl_cube(ds, path, units="m3 m-3"):
    """
    Save the decomposition as a compressed NetCDF (float64, no loss of precision).
    units: units of the original series (soil moisture by default; e.g. "mm/day" for precipitation).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    encoding = {}
    for component in COMPONENTS:
        ds[component].attrs["units"] = units
        encoding[component] = {"zlib": True, "complevel": 4}
    ds.to_netcdf(path, encoding=encoding)
    return path


def load_stl_cube(path):
    """Read a result file completely into memory."""
    with xr.open_dataset(path) as ds:
        return ds.load()
