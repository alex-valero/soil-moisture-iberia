"""
Monthly E-OBS precipitation on the 0.25 deg analysis grid for 1991-2024, to look at the 2010-2024
period in a longer context (step 2 of the check of wet years, decided on 18-nov-2026).

Same steps as crop_eobs.py + make_eobs_monthly.py, straight from the full E-OBS file:
  - pick exactly the points of the analysis grid (same centres, no regridding), lat/lon renamed and
    latitude from north to south;
  - monthly mean daily precipitation in mm/day; a month gets NaN in a pixel if any day is missing.
The 2010-2024 file is not touched; the 2010-2024 part of this one must be identical to it (checked).

The E-OBS station network changes a lot over time, especially before the 2000s and in Portugal, so
the early years are less reliable (see the station distance analysis in 03_eobs_checks).

Output:
    Data\\climate\\processed\\eobs_rr_monthly_1991_2024.nc

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\02_processing\\make_eobs_rr_monthly_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.monthly import monthly_means_from_daily  # noqa: E402

# ---------------- settings ----------------
INPUT_FILE = config.RAW_EOBS_DIR / "rr_ens_mean_0.25deg_reg_v34.0e.nc"
START_DATE = "1991-01-01"
END_DATE = "2024-12-31"
N_MONTHS = 408                    # 34 years
OUTPUT_PATH = config.CLIMATE_PROCESSED / "eobs_rr_monthly_1991_2024.nc"
REFERENCE_PATH = config.CLIMATE_PROCESSED / "eobs_rr_monthly_2010_2024.nc"
ENCODING = {"zlib": True, "complevel": 4}

# ---------------- 1. Daily values on the analysis grid ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
grid_lat = mask_file["lat"].values
grid_lon = mask_file["lon"].values
iberia = mask_file["iberia_mask"].values == 1

source = xr.open_dataset(INPUT_FILE, chunks={"time": 365})
daily = source["rr"].rename({"latitude": "lat", "longitude": "lon"})
daily = daily.sel(time=slice(START_DATE, END_DATE))
daily = daily.sel(lat=grid_lat, lon=grid_lon, method="nearest", tolerance=0.001).load()

# ---------------- 2. Monthly means ----------------
monthly = monthly_means_from_daily(daily).astype("float32")
monthly.attrs = {
    "units": "mm/day",
    "long_name": "mean daily precipitation of the month",
    "source": f"E-OBS v34.0e, {INPUT_FILE.name}, cut to the 0.25 deg Iberia grid; monthly mean (NaN if a day "
              "is missing) by make_eobs_rr_monthly_1991_2024.py",
}

# ---------------- 3. Checks ----------------
values = monthly.values
assert monthly.sizes["time"] == N_MONTHS, monthly.sizes
assert np.allclose(monthly["lat"].values, grid_lat) and np.allclose(monthly["lon"].values, grid_lon)
complete = np.isfinite(values).all(axis=0) & iberia
empty = ~np.isfinite(values).any(axis=0) & iberia
partial = iberia & ~complete & ~empty
print(f"mask pixels: complete {int(complete.sum())}, without any data {int(empty.sum())}, "
      f"with some months missing {int(partial.sum())}")
assert np.nanmin(values) >= 0.0 and np.nanmax(values) <= 100.0, (np.nanmin(values), np.nanmax(values))
reference = xr.open_dataset(REFERENCE_PATH)["rr"]
same_part = monthly.sel(time=slice("2010-01-01", None)).values
assert np.allclose(same_part, reference.values, equal_nan=True), "2010-2024 differs from the existing file"
print("2010-2024 part identical to eobs_rr_monthly_2010_2024.nc")

# ---------------- 4. Save ----------------
monthly.to_dataset(name="rr").to_netcdf(OUTPUT_PATH, encoding={"rr": ENCODING})
print("saved:", OUTPUT_PATH)
