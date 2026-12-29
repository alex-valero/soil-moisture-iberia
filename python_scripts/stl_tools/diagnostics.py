"""
Objective checks of an STL decomposition.

None of them looks at 2014-2016 or any other specific period: they check that the decomposition is
correct and show how the split between trend and residual changes with the trend window.
"""
import numpy as np


def acf(x, lag):
    """Sample autocorrelation of the series x at the given lag (in months)."""
    x = np.asarray(x, dtype="float64")
    x = x - x.mean()
    return float(np.sum(x[:-lag] * x[lag:]) / np.sum(x * x))


def seasonal_leak(resid, months):
    """
    Annual cycle left in the residual: the largest |mean residual of a calendar month|, divided by
    the standard deviation of the residual. Close to 0 = no cycle left; > ~0.5 = badly removed.
    months: calendar month (1-12) of each value of resid.
    """
    resid = np.asarray(resid, dtype="float64")
    largest = 0.0
    for m in np.unique(months):
        month_mean = abs(resid[months == m].mean())
        if month_mean > largest:
            largest = month_mean
    return float(largest / resid.std())


def summarize(y, trend, seasonal, resid, months):
    """
    Summary of one decomposition (one row of the diagnostics table):

      add_err      : max |trend + seasonal + residual - y|; should be ~1e-15 (exact sum).
      var_trend, var_seasonal, var_resid
                   : variance of each component / variance of y. They do not add up to 1 in general
                     because the components are slightly correlated with each other.
      acf1, acf12  : autocorrelation of the residual at 1 and 12 months. Informative only: acf1 > 0 =
                     the residual keeps month-to-month persistence; acf12 < 0 = wet and dry years
                     alternate (also seen in plain anomalies, so it is a property of the data).
      leak         : annual cycle left in the residual (see seasonal_leak): the seasonality check.
      trend_range  : (max - min) of the trend / standard deviation of the series without its cycle.
    """
    y = np.asarray(y, dtype="float64")
    trend = np.asarray(trend, dtype="float64")
    seasonal = np.asarray(seasonal, dtype="float64")
    resid = np.asarray(resid, dtype="float64")
    deseasonalized = y - seasonal

    summary = {
        "add_err": float(np.max(np.abs(trend + seasonal + resid - y))),
        "var_trend": float(trend.var() / y.var()),
        "var_seasonal": float(seasonal.var() / y.var()),
        "var_resid": float(resid.var() / y.var()),
        "acf1": acf(resid, 1),
        "acf12": acf(resid, 12),
        "leak": seasonal_leak(resid, months),
        "trend_range": float((trend.max() - trend.min()) / deseasonalized.std()),
    }
    return summary
