"""
Download the ERA5-Land MONTHLY means of soil moisture (volumetric_soil_water_layer_1, 0-7 cm), 1991-2024,
for the long series (hypothesis H2, decided on 18-nov-2026).

Why the monthly product and not the hourly one used for 2010-2024 (download_era5land_sm.py): it is much
lighter (one request per year instead of one per month of hourly fields), and the monthly mean of the
hourly values is the same as the mean of the daily means. Its 2010-2024 part is compared afterwards with
the series we already have (process_era5land_sm_monthly.py) before using it. The known error of the
ERA5-Land monthly product (September 2022 - February 2024) only affects accumulated variables such as
precipitation, not soil moisture.

Dataset: reanalysis-era5-land-monthly-means, product "monthly_averaged_reanalysis", same box as the
hourly download ([44.5, -10.0, 35.5, 4.5], N W S E).

Resumable: a year already downloaded is skipped. Each year is written first as ".part".

Output:
    Data\\SM\\era5_land_SM_monthly\\era5land_sm_monthly_<YYYY>.nc

Usage (from CarpetaDeTrabajo, with internet access and ~/.cdsapirc):
    python python_scripts\\01_download\\download_era5land_sm_monthly.py
"""
import sys
import time
from pathlib import Path

import cdsapi

# Let Python find config.py, which is in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# ---------------- settings ----------------
AREA = [44.5, -10.0, 35.5, 4.5]           # North, West, South, East (same as the hourly download)
FIRST_YEAR = 1991
LAST_YEAR = 2024
MAX_ATTEMPTS = 4
WAIT_SECONDS = 30
OUTPUT_DIR = config.RAW_ERA5_MONTHLY_DIR

# ---------------- steps ----------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
client = cdsapi.Client()
months = []
for month in range(1, 13):
    months.append(f"{month:02d}")

failed_years = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    target = OUTPUT_DIR / f"era5land_sm_monthly_{year}.nc"
    if target.exists():
        continue
    temp_path = target.with_name(target.name + ".part")
    downloaded = False
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"{year}: attempt {attempt} of {MAX_ATTEMPTS}", flush=True)
        try:
            client.retrieve(
                "reanalysis-era5-land-monthly-means",
                {
                    "product_type": "monthly_averaged_reanalysis",
                    "variable": "volumetric_soil_water_layer_1",
                    "year": str(year),
                    "month": months,
                    "time": "00:00",
                    "area": AREA,
                    # both keys are needed to get a plain NetCDF file and not a zip
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                },
                str(temp_path),
            )
            temp_path.replace(target)
            downloaded = True
            print(f"{year}: OK ({target.stat().st_size / 1024:.0f} kB)", flush=True)
            break
        except Exception as error:
            if temp_path.exists():
                temp_path.unlink()
            print(f"{year}: attempt {attempt} failed: {error}", flush=True)
            time.sleep(WAIT_SECONDS * attempt)
    if not downloaded:
        failed_years.append(year)

# Check: every year is there
missing = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    if not (OUTPUT_DIR / f"era5land_sm_monthly_{year}.nc").exists():
        missing.append(year)
print(f"\nyears downloaded: {LAST_YEAR - FIRST_YEAR + 1 - len(missing)} of {LAST_YEAR - FIRST_YEAR + 1}")
if missing:
    print("missing (run again to retry):", missing)
