"""
ERA5-Land monthly soil moisture (swvl1, 0-7 cm) for 1991-2024 on the 0.25 deg analysis grid, for the long
series (hypothesis H2, decided on 18-nov-2026).

Steps:
  1. Join the yearly files of download_era5land_sm_monthly.py (monthly means of the CDS).
  2. Conservative regrid 0.1 -> 0.25 deg with the same code as the 2010-2024 series
     (preprocessing/regrid.py), onto the grid of the Iberia mask.
  3. CHECK against the 2010-2024 monthly series we already have (aggregated/monthly/era5_monthly.nc, built
     from hourly values -> daily means -> monthly means): the monthly mean of the hourly values should be
     the same. The differences are printed; the file is used only if they are negligible (decided with
     monthly means, with a check).

Output (a new file; era5_monthly.nc is not touched):
    Data\\SM\\processed\\aggregated\\monthly\\era5_monthly_1991_2024.nc   variable swvl1 (m3 m-3)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\process_era5land_sm_monthly.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing.regrid import conservative_regrid, overlap_weights_1d  # noqa: E402
from stl_tools.data import load_cube, load_mask  # noqa: E402

# ---------------- settings ----------------
FIRST_YEAR = 1991
LAST_YEAR = 2024
N_MONTHS = 12 * (LAST_YEAR - FIRST_YEAR + 1)
OUTPUT_PATH = config.MONTHLY_DIR / "era5_monthly_1991_2024.nc"
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- 1. Join the yearly files ----------------
parts = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    source = xr.open_dataset(config.RAW_ERA5_MONTHLY_DIR / f"era5land_sm_monthly_{year}.nc")
    swvl1 = source["swvl1"]
    if "valid_time" in swvl1.dims:
        swvl1 = swvl1.rename({"valid_time": "time"})
    for name in ["expver", "number"]:            # their values change between files
        if name in swvl1.coords:
            swvl1 = swvl1.drop_vars(name)
    parts.append(swvl1.squeeze(drop=True).load())
swvl1 = xr.concat(parts, dim="time")
assert swvl1.dims == ("time", "latitude", "longitude"), swvl1.dims
assert swvl1.sizes["time"] == N_MONTHS, swvl1.sizes

# Label every month with its first day (as the other monthly files)
first_days = []
for label in swvl1["time"].values:
    first_days.append(np.datetime64(str(label)[:7] + "-01"))
swvl1["time"] = np.array(first_days, dtype="datetime64[ns]")
expected = np.arange(np.datetime64(f"{FIRST_YEAR}-01"), np.datetime64(f"{LAST_YEAR + 1}-01"),
                     dtype="datetime64[M]").astype("datetime64[ns]")
assert np.array_equal(swvl1["time"].values, expected), "months missing or repeated"

# ---------------- 2. Conservative regrid to the analysis grid ----------------
mask = load_mask()
grid_lat = mask["lat"].values
grid_lon = mask["lon"].values
pixels = mask.values
lat_weights = overlap_weights_1d(swvl1["latitude"].values, grid_lat)
lon_weights = overlap_weights_1d(swvl1["longitude"].values, grid_lon)
regridded = conservative_regrid(swvl1, lat_weights, lon_weights, "latitude", "longitude",
                                grid_lat, grid_lon, "lat", "lon")
regridded = regridded.transpose("time", "lat", "lon").load()

values = regridded.values
complete = np.isfinite(values).all(axis=0) & pixels
print(f"mask pixels with data every month: {int(complete.sum())} of {int(pixels.sum())}")
print(f"range in the mask: {np.nanmin(values[:, pixels]):.3f} to {np.nanmax(values[:, pixels]):.3f} m3/m3")
assert np.nanmin(values[:, pixels]) >= 0.0 and np.nanmax(values[:, pixels]) <= 0.8, "out of physical range"

# ---------------- 3. Check against the 2010-2024 series built from hourly values ----------------
existing = load_cube("era5", mask)                                  # 2010-2024, masked
new_part = regridded.sel(time=slice("2010-01-01", None)).values[:, pixels]
old_part = existing.values[:, pixels]
difference = new_part - old_part
correlations = []
for p in range(old_part.shape[1]):
    correlations.append(np.corrcoef(new_part[:, p], old_part[:, p])[0, 1])
print("2010-2024, new monthly product - existing series (mask pixels):")
print(f"   mean difference {np.mean(difference):+.5f}, mean |difference| {np.mean(np.abs(difference)):.5f}, "
      f"max |difference| {np.max(np.abs(difference)):.5f} m3/m3")
print(f"   per-pixel correlation: min {np.min(correlations):.4f}, median {np.median(correlations):.4f}")
print(f"   (for scale: std of the monthly series, median over pixels {np.median(old_part.std(axis=0)):.4f} m3/m3)")

# ---------------- 4. Save ----------------
regridded = regridded.astype("float32")
regridded.attrs = {"units": "m3 m-3", "long_name": "ERA5-Land volumetric soil water layer 1 (0-7 cm), monthly mean",
                   "source": "reanalysis-era5-land-monthly-means, monthly_averaged_reanalysis, conservative "
                             "regrid 0.1 -> 0.25 deg by process_era5land_sm_monthly.py"}
regridded.to_dataset(name="swvl1").to_netcdf(OUTPUT_PATH, encoding={"swvl1": COMPRESSION})
print("saved:", OUTPUT_PATH)
