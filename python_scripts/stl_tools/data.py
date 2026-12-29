"""
Loading of the monthly soil moisture data used by STL.

It uses the SAME files and the SAME mask as ROCK-PCA, so that both analyses are comparable:
    aggregated/monthly/era5_monthly.nc   (variable swvl1_daily_mean)
    aggregated/monthly/cci_monthly.nc    (variable sm = ESA CCI GAPFILLED, and gapmask)
    masks/iberia_mask.nc                 (1000 pixels)
All paths come from config.py (they can be redirected with the ROCK_BASE environment variable).

Every array returned here has the dimensions ("time", "lat", "lon"): NaN outside the mask, and no
NaN inside it.
"""
import numpy as np
import pandas as pd
import xarray as xr

import config

# For each product: the monthly file, the variable with the soil moisture, and the name for figures.
PRODUCTS = {
    "era5": {"file": "era5_monthly.nc", "var": "swvl1_daily_mean", "label": "ERA5-Land"},
    "cci": {"file": "cci_monthly.nc", "var": "sm", "label": "ESA CCI SM (GAPFILLED)"},
}


def load_mask():
    """Iberia mask as a True/False map (lat, lon): True = pixel used in the analysis."""
    with xr.open_dataset(config.IBERIA_MASK) as ds:
        mask = (ds["iberia_mask"] == 1).load()
    return mask


def read_monthly_variable(product, variable):
    """Read one variable of the monthly file of a product, as (time, lat, lon) in float64."""
    path = config.MONTHLY_DIR / PRODUCTS[product]["file"]
    with xr.open_dataset(path) as ds:
        da = ds[variable].load()

    # ERA5-Land calls its time dimension "day", CCI calls it "time": use "time" for both.
    if "day" in da.dims:
        da = da.rename(day="time")
    da = da.transpose("time", "lat", "lon").astype("float64")

    # STL needs a regular monthly series: one value per month, no skipped or repeated months.
    times = pd.DatetimeIndex(da["time"].values)
    expected = pd.date_range(times[0], periods=len(times), freq="MS")
    if not (times == expected).all():
        raise ValueError("the time axis is not regular monthly (skipped or repeated months)")
    return da


def apply_mask(da, mask):
    """Set to NaN every pixel outside the mask (the mask must be on the same grid)."""
    same_lat = np.allclose(mask["lat"].values, da["lat"].values)
    same_lon = np.allclose(mask["lon"].values, da["lon"].values)
    if not (same_lat and same_lon):
        raise ValueError("the mask is not on the same grid as the data")
    return da.where(mask.values[None, :, :])


def load_cube(product, mask):
    """ORIGINAL monthly soil moisture (not anomalies) of 'era5' or 'cci', masked to Iberia."""
    da = read_monthly_variable(product, PRODUCTS[product]["var"])
    da = apply_mask(da, mask)

    # Inside the mask there must be no gaps: STL does not accept them.
    n_nan_inside = int(np.isnan(da.values[:, mask.values]).sum())
    if n_nan_inside > 0:
        raise ValueError(f"{product}: {n_nan_inside} NaN values inside the mask (STL does not accept gaps)")
    return da.rename(product)


def load_gapmask(mask):
    """
    MONTHLY fraction of real CCI observations (1 = all days observed, 0 = all days gap-filled).
    It is the monthly mean of the daily CCI GAPFILLED gapmask (1 = measured, 0 = gap-filled).
    """
    da = read_monthly_variable("cci", "gapmask")
    da = apply_mask(da, mask)
    return da.rename("gapmask")
