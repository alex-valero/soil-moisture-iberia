"""
ERA5-Land monthly precipitation (downloaded by download_era5land_precip.py) -> monthly totals in mm on
the 0.25 deg analysis grid.

Steps:
  1. Convert the monthly mean of the daily precipitation (m per day) to the monthly total
     (mm per month): * 1000 * number of days of the month. Which days the "month" covers (calendar
     month or shifted by one day) is not documented; see the download script.
  2. Conservative regrid from 0.1 deg to the 0.25 deg grid of the Iberia mask, with the same
     functions as for swvl1 (preprocessing/regrid.py).

Output:
    Data\\climate\\processed\\era5land_tp_monthly_2010_2024.nc   variable "tp", mm per month

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\02_processing\\process_era5land_precip.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.precipitation import monthly_totals_from_mean_daily_metres  # noqa: E402
from preprocessing.regrid import conservative_regrid, overlap_weights_1d  # noqa: E402

# ---------------- settings ----------------
INPUT_PATH = config.RAW_ERA5_CLIMATE_DIR / "era5land_tp_monthly_00utc_2010_2024.nc"
OUTPUT_PATH = config.CLIMATE_PROCESSED / "era5land_tp_monthly_2010_2024.nc"
N_MONTHS = 180
MAX_MONTHLY_MM = 1500.0           # physical check: no cell should get more than this in one month
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- steps ----------------
source = xr.open_dataset(INPUT_PATH)
print(source)

# The new CDS files call the time "valid_time" and may carry "expver" and "number" (dropped, as for swvl1)
tp = source["tp"]
if "valid_time" in tp.dims:
    tp = tp.rename({"valid_time": "time"})
for name in ["expver", "number"]:
    if name in tp.coords:
        tp = tp.drop_vars(name)
tp = tp.squeeze(drop=True)
assert tp.dims == ("time", "latitude", "longitude"), f"unexpected dimensions {tp.dims}"
assert tp.sizes["time"] == N_MONTHS, f"{tp.sizes['time']} months instead of {N_MONTHS}"

# 1. Monthly totals in mm. The file labels each month with day 2 at 00 UTC (seen on 4-nov-2026), the
#    end of the first 24-hour accumulation; label it with the first day of the month, as E-OBS
first_days = []
for label in tp["time"].values:
    first_days.append(np.datetime64(str(label)[:7] + "-01"))
tp["time"] = np.array(first_days, dtype="datetime64[ns]")
monthly_mm = monthly_totals_from_mean_daily_metres(tp)

# 2. Conservative regrid to the grid of the Iberia mask
mask_file = xr.open_dataset(config.IBERIA_MASK)
grid_lat = mask_file["lat"].values
grid_lon = mask_file["lon"].values
iberia = mask_file["iberia_mask"].values == 1
lat_weights = overlap_weights_1d(tp["latitude"].values, grid_lat)
lon_weights = overlap_weights_1d(tp["longitude"].values, grid_lon)
regridded = conservative_regrid(monthly_mm, lat_weights, lon_weights, "latitude", "longitude",
                                grid_lat, grid_lon, "lat", "lon")
regridded = regridded.transpose("time", "lat", "lon").load()

# Checks before saving
values = regridded.values
has_data = np.isfinite(values)
print(f"mask pixels with data every month: {int(np.sum(has_data.all(axis=0) & iberia))} of 1000")
print(f"min {np.nanmin(values):.2f}, max {np.nanmax(values):.2f} mm per month")
assert np.nanmin(values) >= 0.0 and np.nanmax(values) <= MAX_MONTHLY_MM, "value out of the physical range"
annual_mean = np.nanmean(values[:, iberia]) * 12
print(f"mean over the mask: {annual_mean:.0f} mm per year")

regridded.attrs = {
    "units": "mm per month",
    "long_name": "ERA5-Land total precipitation, monthly total",
    "source": ("reanalysis-era5-land-monthly-means, monthly_averaged_reanalysis_by_hour_of_day at 00:00 "
               "(mean daily precipitation; calendar month or shifted by one day, not documented), * 1000 * days of "
               "the month, conservative regrid 0.1 -> 0.25 deg"),
}
config.CLIMATE_PROCESSED.mkdir(parents=True, exist_ok=True)
regridded.to_dataset(name="tp").to_netcdf(OUTPUT_PATH, encoding={"tp": COMPRESSION})
print("saved:", OUTPUT_PATH)
