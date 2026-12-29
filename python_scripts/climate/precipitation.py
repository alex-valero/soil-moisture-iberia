"""
Monthly and annual precipitation totals, in mm, from the two products:
  - E-OBS: daily sums in mm  -> monthly total = sum of the days of the month.
  - ERA5-Land "monthly averaged by hour of day" at 00:00: mean daily precipitation of the month in
    m per day -> monthly total = value * 1000 * number of days of the month.
"""
import numpy as np
import xarray as xr


def monthly_totals_from_daily(daily):
    """
    Monthly total (mm per month) from daily values (mm per day), with dimension "time".
    A month gets NaN in a cell if any of its days is missing there (no partial sums).
    The result is labelled with the first day of each month.
    """
    total = daily.resample(time="MS").sum(skipna=True)
    days_with_data = daily.notnull().resample(time="MS").sum()
    days_in_month = total["time"].dt.days_in_month
    return total.where(days_with_data == days_in_month)


def monthly_totals_from_mean_daily_metres(mean_daily_metres):
    """Monthly total (mm per month) from a monthly mean of the daily precipitation in m per day."""
    days_in_month = mean_daily_metres["time"].dt.days_in_month
    return mean_daily_metres * 1000.0 * days_in_month


def annual_totals(monthly):
    """Annual total (mm per year) from monthly totals; NaN if any of the 12 months is missing."""
    total = monthly.groupby("time.year").sum(skipna=True)
    months_with_data = monthly.notnull().groupby("time.year").sum()
    return total.where(months_with_data == 12)


def regional_mean(field, region):
    """Simple mean over the pixels where `region` (2D boolean, lat x lon) is True, for each time."""
    region_array = xr.DataArray(region, dims=["lat", "lon"], coords={"lat": field["lat"], "lon": field["lon"]})
    return field.where(region_array).mean(dim=["lat", "lon"])


def ratio_by_year(annual_a, annual_b, region):
    """Ratio of the regional means of two annual totals (a / b), for each year."""
    return regional_mean(annual_a, region) / regional_mean(annual_b, region)


def common_pixels(fields):
    """2D boolean: pixels with data at every time step in every field of the list."""
    common = None
    for field in fields:
        has_data = np.isfinite(field.values).all(axis=0)
        if common is None:
            common = has_data
        else:
            common = common & has_data
    return common


def monthly_anomalies(monthly):
    """Monthly values minus the mean of the same calendar month over the whole period (as `anom`)."""
    climatology = monthly.groupby("time.month").mean("time")
    return monthly.groupby("time.month") - climatology


def correlation_maps(field_a, field_b):
    """
    Pearson and Spearman correlation in time between two fields (time, lat, lon), pixel by pixel.
    Spearman = Pearson of the ranks (less sensitive to a few extreme months). NaN where a pixel has
    missing values in either field.
    """
    from scipy.stats import rankdata

    values_a = field_a.values
    values_b = field_b.values
    n_lat = values_a.shape[1]
    n_lon = values_a.shape[2]
    pearson = np.full((n_lat, n_lon), np.nan)
    spearman = np.full((n_lat, n_lon), np.nan)
    for i in range(n_lat):
        for j in range(n_lon):
            series_a = values_a[:, i, j]
            series_b = values_b[:, i, j]
            if not (np.isfinite(series_a).all() and np.isfinite(series_b).all()):
                continue
            pearson[i, j] = np.corrcoef(series_a, series_b)[0, 1]
            spearman[i, j] = np.corrcoef(rankdata(series_a), rankdata(series_b))[0, 1]
    return pearson, spearman
