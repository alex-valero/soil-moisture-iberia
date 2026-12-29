"""
Per-pixel linear slope of a monthly (time, lat, lon) cube, e.g. the STL trend.

Two estimators, so that their maps can be compared:
  * "theilsen": Theil-Sen (median of the slopes between all pairs of months; scipy.stats.theilslopes).
    Robust to extreme values.
  * "ols": slope of the least-squares line (np.polyfit, degree 1).

Time axis: month number / 12, i.e. years since the first month of the series, so the slope is given
PER DECADE (x10) in the units of the input. Descriptive only: no significance is computed.
"""
import numpy as np
import xarray as xr
from scipy import stats

METHODS = ["theilsen", "ols"]


def slope_per_decade(y, method):
    """Slope of a monthly series y (no NaN), per decade."""
    years = np.arange(len(y)) / 12.0
    if method == "theilsen":
        slope_per_year = stats.theilslopes(y, years)[0]
    elif method == "ols":
        slope_per_year = np.polyfit(years, y, 1)[0]
    else:
        raise ValueError(f"unknown method {method!r}; use one of {METHODS}")
    return float(slope_per_year) * 10.0


def slope_map(cube, method, start=None, end=None):
    """
    (lat, lon) map with the slope per decade of each pixel of a monthly (time, lat, lon) cube.
    start (e.g. "2011-01-01") leaves the months before it out of the fit, and end (e.g. "2009-12-31")
    the months after it (both included in the fit). Pixels that are NaN over the whole series (outside
    the mask) stay NaN; a pixel that is only partly NaN is an error.
    """
    cube = cube.transpose("time", "lat", "lon")
    cube = cube.sel(time=slice(start, end))
    values = cube.values
    finite = np.isfinite(values)
    complete = finite.all(axis=0)
    if (finite.any(axis=0) & ~complete).any():
        raise ValueError("some pixels have partial gaps; the slope needs complete series")

    slopes = np.full(values.shape[1:], np.nan)
    for i, j in np.argwhere(complete):
        slopes[i, j] = slope_per_decade(values[:, i, j], method)

    first_month = str(cube["time"].values[0])[:7]
    last_month = str(cube["time"].values[-1])[:7]
    result = xr.DataArray(slopes, dims=("lat", "lon"), coords={"lat": cube["lat"], "lon": cube["lon"]},
                          attrs={"method": method, "period": f"{first_month} to {last_month}",
                                 "units": "input units per decade"})
    return result
