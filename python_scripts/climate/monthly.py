"""
Monthly means of daily climate fields (E-OBS precipitation and temperature).

Precipitation is kept as the mean daily rate of the month (mm per day) and not as the monthly total
(mm per month), so that the length of the month (28 to 31 days, leap years) does not enter the values
(decided on 10-nov-2026). Monthly total = mean daily rate * days of the month.
"""


def standardized_monthly_anomalies(monthly):
    """
    `zanom` as for soil moisture (03_masks_aggregation/make_anomalies.py): monthly value minus the mean
    of the same calendar month over the whole period, divided by ONE standard deviation per pixel (that
    of its own anomalies, not one per month). Returns (zanom, standard deviation per pixel).
    """
    climatology = monthly.groupby("time.month").mean("time")
    anomalies = (monthly.groupby("time.month") - climatology).drop_vars("month", errors="ignore")
    std_per_pixel = anomalies.std("time")
    return anomalies / std_per_pixel, std_per_pixel


def monthly_means_from_daily(daily):
    """
    Monthly mean of daily values, with dimension "time". A month gets NaN in a cell if any of its
    days is missing there (no partial means). The result is labelled with the first day of each month.
    """
    mean = daily.resample(time="MS").mean(skipna=True)
    days_with_data = daily.notnull().resample(time="MS").sum()
    days_in_month = mean["time"].dt.days_in_month
    return mean.where(days_with_data == days_in_month)
