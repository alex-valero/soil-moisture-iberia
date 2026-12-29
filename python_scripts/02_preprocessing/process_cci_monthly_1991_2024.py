"""
ESA CCI SM GAPFILLED v09.2 monthly means for 1991-2024 on the 0.25 deg analysis grid, for the long series
(hypothesis H2, decided on 18-nov-2026).

Same method as the 2010-2024 series (process_cci.py + aggregate_temporal.py): daily files cropped to the
agreed box (lat 35.8-43.9, lon -9.6-4.4), then the simple mean of the valid days of each month. Only the
variables needed are kept: sm (soil moisture) and gapmask (1 = measured, 0 = gap-filled; its monthly mean
is the fraction of real observations).

Steps:
  1. 1991-2009 (new) and 2010 (only to check the method), year by year (each year opens 365-366 global
     files, so this is slow).
  2. CHECK: the recomputed 2010 must match aggregated/monthly/cci_monthly.nc in the mask pixels.
  3. Join 1991-2009 with the existing 2010-2024 monthly series.
  4. Print, year by year, the mask pixels with missing months and the mean observed fraction (gapmask):
     before 2007 there are fewer satellites, so more of the series is gap-filled.

Output (a new file; cci_monthly.nc is not touched):
    Data\\SM\\processed\\aggregated\\monthly\\cci_monthly_1991_2024.nc   variables sm (m3 m-3), gapmask (0-1)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\process_cci_monthly_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools.data import load_mask  # noqa: E402

# ---------------- settings ----------------
NEW_YEARS = list(range(1991, 2010))
CHECK_YEAR = 2010
LAT_MIN, LAT_MAX = 35.8, 43.9           # same box as process_cci.py
LON_MIN, LON_MAX = -9.6, 4.4
VARIABLES = ["sm", "gapmask"]
EXISTING_PATH = config.MONTHLY_DIR / "cci_monthly.nc"
OUTPUT_PATH = config.MONTHLY_DIR / "cci_monthly_1991_2024.nc"
COMPRESSION = {"zlib": True, "complevel": 4}


def crop(ds):
    """Keep the variables needed and the box of the analysis (CCI latitude goes north to south)."""
    return ds[VARIABLES].sel(lat=slice(LAT_MAX, LAT_MIN), lon=slice(LON_MIN, LON_MAX))


def monthly_means_of_year(year):
    """Monthly means (simple mean of the valid days) of sm and gapmask for one year."""
    files = sorted((config.RAW_CCI_DIR / str(year)).glob(
        "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED_GAPFILLED-*-fv09.2.nc"))
    if len(files) not in (365, 366):
        raise ValueError(f"{year}: {len(files)} daily files")
    daily = xr.open_mfdataset(files, combine="by_coords", preprocess=crop, engine="netcdf4").load()
    return daily.resample(time="1MS").mean(skipna=True)


# ---------------- 1. Monthly means, year by year ----------------
mask = load_mask()
pixels = mask.values
new_parts = []
for year in NEW_YEARS + [CHECK_YEAR]:
    monthly = monthly_means_of_year(year)
    if year == CHECK_YEAR:
        check = monthly
    else:
        new_parts.append(monthly)
    print(f"{year}: done", flush=True)

# ---------------- 2. Check the method with 2010 ----------------
existing = xr.open_dataset(EXISTING_PATH)
same_year = existing.sel(time=slice(f"{CHECK_YEAR}-01-01", f"{CHECK_YEAR}-12-31"))
if not (np.allclose(check["lat"].values, existing["lat"].values) and np.allclose(check["lon"].values, existing["lon"].values)):
    raise ValueError("the recomputed grid is not the grid of cci_monthly.nc")
for variable in VARIABLES:
    difference = check[variable].values[:, pixels] - same_year[variable].values[:, pixels]
    print(f"check {CHECK_YEAR}, {variable}: max |difference| {np.nanmax(np.abs(difference)):.2e}")
    if np.nanmax(np.abs(difference)) > 1e-5:
        raise ValueError(f"{variable}: the recomputed {CHECK_YEAR} does not match cci_monthly.nc")

# ---------------- 3. Join with the existing 2010-2024 ----------------
new = xr.concat(new_parts, dim="time")
long_series = xr.concat([new, existing[VARIABLES]], dim="time")
if long_series.sizes["time"] != 408:
    raise ValueError(f"{long_series.sizes['time']} months instead of 408")

# ---------------- 4. Missing values and observed fraction, year by year ----------------
sm = long_series["sm"].values
gapmask = long_series["gapmask"].values
years = long_series["time"].dt.year.values
print("\nyear  mask pixels with a missing month  mean observed fraction (gapmask)")
for year in range(1991, 2025):
    rows = years == year
    with_missing = int((~np.isfinite(sm[rows][:, pixels])).any(axis=0).sum())
    observed = np.nanmean(gapmask[rows][:, pixels])
    print(f"{year}  {with_missing:5d}  {observed:.2f}")
print(f"range of sm in the mask: {np.nanmin(sm[:, pixels]):.3f} to {np.nanmax(sm[:, pixels]):.3f} m3/m3")

# ---------------- 5. Save ----------------
long_series.attrs = {
    "title": "ESA CCI SM COMBINED GAPFILLED v09.2, monthly means, Iberian box, 1991-2024",
    "method": "daily files cropped to lat 35.8-43.9, lon -9.6-4.4; simple mean of the valid days of each month; "
              "1991-2009 by process_cci_monthly_1991_2024.py, 2010-2024 copied from cci_monthly.nc",
}
encoding = {}
for variable in VARIABLES:
    encoding[variable] = COMPRESSION
long_series.to_netcdf(OUTPUT_PATH, encoding=encoding)
print("saved:", OUTPUT_PATH)
