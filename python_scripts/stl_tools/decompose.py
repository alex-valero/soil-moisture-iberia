"""
STL decomposition (Cleveland et al. 1990):  y(t) = trend(t) + seasonal(t) + residual(t).

This is a thin wrapper around statsmodels.tsa.seasonal.STL; it does not reimplement the algorithm.
What it adds:
  * "Periodic" seasonality (the same annual cycle every year), which statsmodels does not offer
    directly. It is emulated like the option s.window = "periodic" of R's stl function: a huge
    seasonal window with degree 0, and then the seasonal component is replaced by the mean of each
    calendar month. The residual is recomputed as y - trend - seasonal, so the sum is exact.
  * The conversion of a trend window given in years into an odd number of months.
  * The decomposition of a whole (time, lat, lon) cube, pixel by pixel.

With robust=False STL is LINEAR: STL(a*y + b) = a*STL(y) (+ b in the trend), so it makes no difference
whether each pixel is standardized before or after decomposing (a test checks this).
"""
import numpy as np
import xarray as xr
from statsmodels.tsa.seasonal import STL

PERIOD = 12  # monthly data: 12 points per annual cycle


def trend_window_from_years(years, period=PERIOD):
    """
    Trend window in months for a duration in years. It must be odd so that the window is centred
    on each month: 1 year -> 13, 3 -> 37, 5 -> 61, 7 -> 85 months.
    """
    months = int(round(years * period))
    if months % 2 == 0:
        months = months + 1
    return months


def window_name(years):
    """Label of a trend window for files, tables and figures: 1 -> '1 year', 5 -> '5 years'."""
    if years == 1:
        return f"{years:g} year"
    return f"{years:g} years"


def describe_settings(trend_window, seasonal="periodic", robust=False):
    """Short text with the STL settings, used in figure titles and NetCDF attributes."""
    if seasonal == "periodic":
        seasonal_text = "periodic"
    else:
        seasonal_text = f"window {seasonal}"
    robust_text = "yes" if robust else "no"
    return f"seasonal {seasonal_text}; trend {trend_window} months; robust {robust_text}"


def check_settings(trend_window, seasonal, period=PERIOD):
    """Stop with an error if the STL settings are not valid."""
    if seasonal != "periodic":
        if not isinstance(seasonal, int) or seasonal < 7 or seasonal % 2 == 0:
            raise ValueError("seasonal must be 'periodic' or an odd integer >= 7")
    if trend_window % 2 == 0 or trend_window <= period:
        raise ValueError("trend must be odd and greater than the period")


def stl_series(y, trend_window, seasonal="periodic", robust=False, period=PERIOD):
    """
    STL of one series without gaps.

    y            : 1D array (e.g. the 180 monthly values of one pixel)
    trend_window : trend window in months (odd), e.g. 61 for 5 years
    seasonal     : "periodic" (same cycle every year) or an odd integer >= 7 = window, in years,
                   used to smooth each calendar month (the cycle can then change slowly)
    robust       : True = give less weight to extreme months
    Returns (trend, seasonal, residual): three arrays that add up exactly to y.
    """
    check_settings(trend_window, seasonal, period)
    y = np.asarray(y, dtype="float64")
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError("y must be 1D and free of NaN/inf (STL does not accept gaps)")
    n_months = len(y)
    if n_months < 2 * period:
        raise ValueError("at least 2 full cycles are needed")

    # Periodic seasonality: huge seasonal window + degree 0 (each calendar month ~ its mean).
    if seasonal == "periodic":
        seasonal_window = 10 * n_months + 1
        seasonal_degree = 0
    else:
        seasonal_window = seasonal
        seasonal_degree = 1  # statsmodels' default

    result = STL(y, period=period, seasonal=seasonal_window, seasonal_deg=seasonal_degree,
                 trend=trend_window, low_pass=None, robust=robust).fit()
    trend = np.asarray(result.trend)
    seasonal_part = np.asarray(result.seasonal)

    # Periodic seasonality: replace the seasonal component by the exact mean of each calendar month.
    if seasonal == "periodic":
        month_index = np.arange(n_months) % period
        month_means = np.zeros(period)
        for k in range(period):
            month_means[k] = seasonal_part[month_index == k].mean()
        seasonal_part = month_means[month_index]

    residual = y - trend - seasonal_part
    return trend, seasonal_part, residual


def stl_cube(cube, trend_window, seasonal="periodic", robust=False, n_jobs=1):
    """
    STL of every pixel of a (time, lat, lon) cube. Returns a Dataset with trend, seasonal and resid.
    Pixels that are NaN over the whole series (outside the mask) stay NaN; a pixel that is only
    partly NaN is an error. n_jobs > 1 runs the pixels in parallel (needs joblib).
    """
    cube = cube.transpose("time", "lat", "lon")
    values = cube.values
    finite = np.isfinite(values)
    complete = finite.all(axis=0)                 # pixels with the whole series
    partly_missing = finite.any(axis=0) & ~complete
    if partly_missing.any():
        raise ValueError("some pixels have partial gaps; STL needs complete series")

    trend = np.full(values.shape, np.nan)
    seasonal_part = np.full(values.shape, np.nan)
    residual = np.full(values.shape, np.nan)
    pixel_positions = np.argwhere(complete)       # (row, column) of each pixel to decompose

    if n_jobs == 1:
        for i, j in pixel_positions:
            t, s, r = stl_series(values[:, i, j], trend_window, seasonal, robust)
            trend[:, i, j] = t
            seasonal_part[:, i, j] = s
            residual[:, i, j] = r
    else:
        from joblib import Parallel, delayed
        jobs = []
        for i, j in pixel_positions:
            jobs.append(delayed(stl_series)(values[:, i, j], trend_window, seasonal, robust))
        results = Parallel(n_jobs=n_jobs)(jobs)
        for k in range(len(pixel_positions)):
            i, j = pixel_positions[k]
            t, s, r = results[k]
            trend[:, i, j] = t
            seasonal_part[:, i, j] = s
            residual[:, i, j] = r

    dims = ("time", "lat", "lon")
    ds = xr.Dataset({"trend": (dims, trend), "seasonal": (dims, seasonal_part), "resid": (dims, residual)},
                    coords=cube.coords)
    return ds
