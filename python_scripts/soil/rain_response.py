"""
Response of soil moisture to rain after a dry period (hypothesis H4).

For each pixel, with monthly anomalies:
  1. rain_3 = mean rain anomaly of the month and the 2 months before.
  2. soil moisture anomaly = a + b * rain_3   (least squares over the analysis months)
  3. residual r = soil moisture anomaly - (a + b * rain_3): what rain does not explain.
  4. D = mean rain anomaly of the 12 months before those 3 months ("how dry it came").
  5. r = c0 + c * D. c > 0: the drier the pixel came, the more negative the residual, i.e. the soil
     responds worse to new rain. Also with the linear trend in time removed from r and D first.

All arrays here are (n_months, n_pixels): one column per pixel.
"""
import numpy as np


def monthly_anomalies(values, months):
    """
    Each value minus the mean of its calendar month (NaN ignored in the mean).
    values: (n_months, n_pixels); months: (n_months,) calendar month of each row (1-12).
    """
    anomalies = np.full(values.shape, np.nan)
    for month in range(1, 13):
        rows = months == month
        climatology = np.nanmean(values[rows], axis=0)
        anomalies[rows] = values[rows] - climatology
    return anomalies


def mean_of_previous_months(values, first_lag, last_lag):
    """
    For each month t, the mean of the months t - last_lag ... t - first_lag (both included).
    Rows without all those months before them are NaN.
    Example: first_lag=0, last_lag=2 gives the month and the 2 before (rain_3);
             first_lag=3, last_lag=14 gives the 12 months before those 3 (D).
    """
    n_months = values.shape[0]
    result = np.full(values.shape, np.nan)
    for t in range(last_lag, n_months):
        window = values[t - last_lag:t - first_lag + 1]
        result[t] = window.mean(axis=0)
    return result


def fit_line(x, y):
    """Least-squares straight line y = intercept + slope * x. Returns (intercept, slope)."""
    x_mean = x.mean()
    y_mean = y.mean()
    slope = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    intercept = y_mean - slope * x_mean
    return intercept, slope


def remove_linear_trend(values):
    """`values` minus its least-squares straight line in time (time = 0, 1, 2, ...)."""
    time = np.arange(len(values), dtype="float64")
    intercept, slope = fit_line(time, values)
    return values - (intercept + slope * time)


def rain_response(soil_anomalies, rain_3, dryness):
    """
    Steps 2, 3 and 5 for every pixel.
    soil_anomalies, rain_3, dryness: (n_months, n_pixels), only the analysis months.
    A pixel with any NaN in its three series gets NaN everywhere.

    Returns a dictionary:
        a, b                      (n_pixels,)   rain-soil moisture line
        residual                  (n_months, n_pixels)
        c0, c                     (n_pixels,)   residual = c0 + c * D
        c0_detrended, c_detrended (n_pixels,)   the same after removing the linear trend in time
                                                from the residual and from D
    """
    n_months, n_pixels = soil_anomalies.shape
    result = {}
    for name in ["a", "b", "c0", "c", "c0_detrended", "c_detrended"]:
        result[name] = np.full(n_pixels, np.nan)
    result["residual"] = np.full((n_months, n_pixels), np.nan)

    for pixel in range(n_pixels):
        soil = soil_anomalies[:, pixel]
        rain = rain_3[:, pixel]
        dry = dryness[:, pixel]
        if not (np.isfinite(soil).all() and np.isfinite(rain).all() and np.isfinite(dry).all()):
            continue
        a, b = fit_line(rain, soil)
        residual = soil - (a + b * rain)
        c0, c = fit_line(dry, residual)
        c0_detrended, c_detrended = fit_line(remove_linear_trend(dry), remove_linear_trend(residual))

        result["a"][pixel] = a
        result["b"][pixel] = b
        result["residual"][:, pixel] = residual
        result["c0"][pixel] = c0
        result["c"][pixel] = c
        result["c0_detrended"][pixel] = c0_detrended
        result["c_detrended"][pixel] = c_detrended
    return result


def asymmetric_response(residual, dryness, with_time):
    """
    Asymmetric version of step 5: separate slopes for the months that come from a dry period (D < 0)
    and from a wet one (D > 0), in one least-squares fit with a bend at D = 0:

        residual = c0 + c_dry * min(D, 0) + c_wet * max(D, 0)   [+ d * time]

    c_dry > 0: the drier the pixel came, the lower the residual. c_wet > 0: the wetter it came, the
    higher. With with_time=True a straight line in time is fitted at the same time, which removes a
    slow common drift without changing what D < 0 means (D stays "drier than normal").

    residual, dryness: (n_months, n_pixels). A pixel with any NaN, or with fewer than 12 months on
    either side of D = 0, gets NaN.
    Returns a dictionary of (n_pixels,) arrays: c_dry, c_wet, n_dry_months, n_wet_months.
    """
    n_months, n_pixels = residual.shape
    time = np.arange(n_months, dtype="float64")
    result = {}
    for name in ["c_dry", "c_wet", "n_dry_months", "n_wet_months"]:
        result[name] = np.full(n_pixels, np.nan)

    for pixel in range(n_pixels):
        r = residual[:, pixel]
        d = dryness[:, pixel]
        if not (np.isfinite(r).all() and np.isfinite(d).all()):
            continue
        n_dry = int((d < 0).sum())
        n_wet = int((d > 0).sum())
        result["n_dry_months"][pixel] = n_dry
        result["n_wet_months"][pixel] = n_wet
        if n_dry < 12 or n_wet < 12:
            continue
        columns = [np.ones(n_months), np.minimum(d, 0.0), np.maximum(d, 0.0)]
        if with_time:
            columns.append(time)
        design = np.column_stack(columns)
        coefficients = np.linalg.lstsq(design, r, rcond=None)[0]
        result["c_dry"][pixel] = coefficients[1]
        result["c_wet"][pixel] = coefficients[2]
    return result
