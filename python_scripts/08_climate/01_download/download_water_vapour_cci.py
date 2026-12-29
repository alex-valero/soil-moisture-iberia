"""
Download (cut to Iberia) the ESA CCI total column water vapour over land, monthly, 2010-2023.

Product: Water_Vapour_cci TCWV-land, level 3, 0.05 deg, monthly, version 4.2 (merged MODIS Terra/Aqua
and other sensors). The record ends in December 2023. In some CEDA records v4.2 is still marked
"preview"; check its publication state before citing.

Variables kept: tcwv (kg m-2), num_days_tcwv (days of the month with a valid value), tcwv_err and
tcwv_ran (kg m-2, retrieval uncertainties). Kept at 0.05 deg (165 x 280 cells); going to 0.25 deg
(5 x 5 cells, with aligned edges) is a later step, after looking at the gaps.

Output:
    Data\\climate\\esa_cci\\water_vapour\\esacci_tcwv_iberia_005deg_2010_2023.nc

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\08_climate\\01_download\\download_water_vapour_cci.py
"""
import sys
from pathlib import Path

import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.esa_cci import check_box, read_iberia_box  # noqa: E402

# ---------------- settings ----------------
START_YEAR = 2010
END_YEAR = 2023
FOLDER = "water_vapour/data/TCWV-land/L3/v4.2/0.05deg/monthly"
VARIABLES = ["tcwv", "num_days_tcwv", "tcwv_err", "tcwv_ran"]
N_LAT = 165                       # 0.05 deg cells between 35.75 and 44.0 N
N_LON = 280                       # 0.05 deg cells between 9.5 W and 4.5 E
OUTPUT_PATH = config.CLIMATE_ESA_CCI / "water_vapour" / "esacci_tcwv_iberia_005deg_2010_2023.nc"
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- steps ----------------
if OUTPUT_PATH.exists():
    print("already downloaded:", OUTPUT_PATH)
    sys.exit(0)

months = []
for year in range(START_YEAR, END_YEAR + 1):
    for month in range(1, 13):
        print(f"{year}-{month:02d}", flush=True)
        file_name = f"ESACCI-WATERVAPOUR-L3S-TCWV-MERGED-005deg-{year}{month:02d}-fv4.2.nc"
        box = read_iberia_box(f"{FOLDER}/{year}/{file_name}", VARIABLES)
        check_box(box, N_LAT, N_LON)
        months.append(box)

output = xr.concat(months, dim="time")
n_months = 12 * (END_YEAR - START_YEAR + 1)
assert output.sizes["time"] == n_months, f"{output.sizes['time']} months instead of {n_months}"
output.attrs = {"source": "ESA Water_Vapour_cci TCWV-land L3 0.05 deg monthly v4.2, cut to Iberia by "
                          "download_water_vapour_cci.py"}
encoding = {}
for name in output.data_vars:
    encoding[name] = COMPRESSION
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output.to_netcdf(OUTPUT_PATH, encoding=encoding)
print(f"saved: {OUTPUT_PATH} ({n_months} months)")
