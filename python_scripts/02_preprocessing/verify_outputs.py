"""
Verification script for the ERA5-Land and CCI processed NetCDF outputs.
Run this with the same venv used to build the files (needs xarray + netCDF4).

Usage:
    python verify_outputs.py
    (default paths come from config.py)

    Or, to override without editing the file:
    python verify_outputs.py /path/to/era5land.nc /path/to/cci.nc
"""
import sys
import xarray as xr
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# --- Default paths (from config.py) ---
ERA5_PATH = str(config.ERA5_DAILY)
CCI_PATH = str(config.CCI_DAILY)

# Allow overriding via command-line args if given, otherwise use the defaults above
if len(sys.argv) >= 3:
    era5_path, cci_path = sys.argv[1], sys.argv[2]
else:
    era5_path, cci_path = ERA5_PATH, CCI_PATH

print(f"ERA5-Land file: {era5_path}")
print(f"CCI file:       {cci_path}")

print("=" * 70)
print("ERA5-Land file")
print("=" * 70)
ds = xr.open_dataset(era5_path)
print(ds)
print()
print("Variables:", list(ds.data_vars))
print("Dims:", dict(ds.sizes))
assert "valid_time" in ds.dims, "Missing valid_time dim on hourly var"
assert "day" in ds.dims, "Missing day dim on daily vars"

# Pick a mid-series day and grid cell to cross-check daily_00utc vs raw hourly value
lat0 = ds.latitude.values[len(ds.latitude) // 2]
lon0 = ds.longitude.values[len(ds.longitude) // 2]
day0 = ds.day.values[100]  # arbitrary day well inside the series

day_ts = np.datetime64(day0, "D")
hourly_at_00 = ds["swvl1"].sel(
    valid_time=str(day_ts) + "T00:00:00", latitude=lat0, longitude=lon0, method="nearest"
).values
daily_00 = ds["swvl1_daily_00utc"].sel(day=day0, latitude=lat0, longitude=lon0, method="nearest").values

print(f"\nCheck 1 - swvl1_daily_00utc vs raw hourly at 00:00 UTC (day={day0}):")
print(f"  hourly value  = {float(hourly_at_00):.6f}")
print(f"  daily_00utc   = {float(daily_00):.6f}")
print(f"  match: {np.isclose(hourly_at_00, daily_00)}")

# Cross-check daily mean against manual mean of the 24 hours
day_start = str(day_ts) + "T00:00:00"
day_end = str(day_ts) + "T23:00:00"
hourly_day = ds["swvl1"].sel(
    valid_time=slice(day_start, day_end), latitude=lat0, longitude=lon0
).values
manual_mean = float(np.nanmean(hourly_day))
daily_mean = float(ds["swvl1_daily_mean"].sel(day=day0, latitude=lat0, longitude=lon0, method="nearest").values)

print(f"\nCheck 2 - swvl1_daily_mean vs manual mean of 24 hours (day={day0}):")
print(f"  n hours found = {len(hourly_day)}")
print(f"  manual mean   = {manual_mean:.6f}")
print(f"  daily_mean    = {daily_mean:.6f}")
print(f"  match: {np.isclose(manual_mean, daily_mean)}")

print(f"\nBBOX check: lat range [{float(ds.latitude.min()):.2f}, {float(ds.latitude.max()):.2f}], "
      f"lon range [{float(ds.longitude.min()):.2f}, {float(ds.longitude.max()):.2f}]")
print(f"Time range (valid_time): {ds.valid_time.values[0]} to {ds.valid_time.values[-1]}")
print(f"Time range (day):        {ds.day.values[0]} to {ds.day.values[-1]}")
ds.close()

print()
print("=" * 70)
print("CCI file")
print("=" * 70)
ds2 = xr.open_dataset(cci_path)
print(ds2)
print()
print("Variables:", list(ds2.data_vars))
print("Dims:", dict(ds2.sizes))
print(f"BBOX check: lat range [{float(ds2.lat.min()):.2f}, {float(ds2.lat.max()):.2f}], "
      f"lon range [{float(ds2.lon.min()):.2f}, {float(ds2.lon.max()):.2f}]")
print(f"Time range: {ds2.time.values[0]} to {ds2.time.values[-1]}")
n_expected_days = (np.datetime64(ds2.time.values[-1], "D") - np.datetime64(ds2.time.values[0], "D")).astype(int) + 1
print(f"n timesteps = {ds2.sizes['time']}, expected (if daily, no gaps) = {n_expected_days}")
ds2.close()

print("\nDone.")
