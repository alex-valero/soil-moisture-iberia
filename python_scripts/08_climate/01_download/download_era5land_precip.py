"""
Download the ERA5-Land monthly precipitation (total_precipitation) for Iberia, 2010-2024, from the CDS.

Which product, and why:
    Dataset "reanalysis-era5-land-monthly-means", product type
    "monthly_averaged_reanalysis_by_hour_of_day", hour 00:00.
    The usual product type ("monthly_averaged_reanalysis") is WRONG for all accumulated variables
    (precipitation included) from September 2022 to February 2024, and ECMWF does not replace it;
    ECMWF's workaround is the "by hour of day" product at 00:00:
    https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370

What the values are:
    In ERA5-Land the precipitation is accumulated from 00 UTC, so the value at 00:00 of a day is the
    precipitation of the PREVIOUS day, and the monthly mean of the 00:00 values is a mean daily
    precipitation in m per day. Which days it covers is NOT documented: if it is the 00:00 values of
    days 1..n, it is shifted by one day from the calendar month; the file labels every month with
    day 2 at 00 UTC (seen on 4-nov-2026), which suggests it is the 00:00 values of days 2..n+1, that
    is, the calendar month. Not confirmed.

Area: the same box as the swvl1 download ([North, West, South, East] = [44.5, -10.0, 35.5, 4.5]).

Requirements: cdsapi + ~/.cdsapirc with the CDS key (as for the ERA5-Land soil moisture).

Output:
    Data\\climate\\era5_land\\era5land_tp_monthly_00utc_2010_2024.nc

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\08_climate\\01_download\\download_era5land_precip.py
"""
import os
import sys
from pathlib import Path

import cdsapi

# Let Python find config.py, which is in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ---------------- settings ----------------
AREA = [44.5, -10.0, 35.5, 4.5]   # [North, West, South, East], as for swvl1
START_YEAR = 2010
END_YEAR = 2024                   # inclusive
OUTPUT_PATH = config.RAW_ERA5_CLIMATE_DIR / "era5land_tp_monthly_00utc_2010_2024.nc"

# ---------------- steps ----------------
if OUTPUT_PATH.exists():
    print("already downloaded:", OUTPUT_PATH)
    sys.exit(0)

years = []
for year in range(START_YEAR, END_YEAR + 1):
    years.append(str(year))
months = []
for month in range(1, 13):
    months.append(f"{month:02d}")

config.RAW_ERA5_CLIMATE_DIR.mkdir(parents=True, exist_ok=True)
temp_path = str(OUTPUT_PATH) + ".part"
client = cdsapi.Client()
client.retrieve(
    "reanalysis-era5-land-monthly-means",
    {
        "product_type": ["monthly_averaged_reanalysis_by_hour_of_day"],
        "variable": ["total_precipitation"],
        "year": years,
        "month": months,
        "time": ["00:00"],
        "area": AREA,
        # both keys are needed to get a plain NetCDF and not a zip (see the swvl1 download)
        "data_format": "netcdf",
        "download_format": "unarchived",
    },
    temp_path,
)
os.replace(temp_path, OUTPUT_PATH)
print(f"saved: {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1024**2:.1f} MB)")
