"""
Download (cut to Iberia) the ESA CCI Land Surface Temperature, monthly, 2010-2024.

Product: LST_cci Multisensor IR CDR, level 3 supercollated (L3S), 0.01 deg, monthly, version 3.00
(doi:10.5285/b8be3f3993e54d309fddf61ea5d3674f). Sensors in our period: AATSR until March 2012,
MODIS Terra from April 2012 to November 2018, SLSTR-B from December 2018: the changes of sensor (and of
overpass time) can create jumps.

Two files per month:
    DAY     mean of the clear-sky daytime overpasses of the month (around 10:00-10:30 local solar time)
    NIGHT   mean of the clear-sky night-time overpasses
LST is only measured under clear sky, so a cell can have few or no observations in a cloudy month.

Variables kept (for day and night): lst (K), lst_uncertainty (K) and n (number of clear-sky pixels in
the monthly mean). The files are read through OPeNDAP, only inside the box of the analysis grid
(825 x 1400 cells of 0.01 deg); they are kept at 0.01 deg, one file per month. Going to 0.25 deg (and
the minimum number of observations) is a later step, after looking at the gaps.

Resumable: a month whose file already exists is skipped.

Output:
    Data\\climate\\esa_cci\\lst\\esacci_lst_iberia_001deg_<YYYYMM>.nc

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\08_climate\\01_download\\download_lst_cci.py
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
END_YEAR = 2024
FOLDER = "land_surface_temperature/data/MULTISENSOR_IRCDR/L3S/0.01/v3.00/monthly"
VARIABLES = ["lst", "lst_uncertainty", "n"]
N_LAT = 825                       # 0.01 deg cells between 35.75 and 44.0 N
N_LON = 1400                      # 0.01 deg cells between 9.5 W and 4.5 E
OUTPUT_DIR = config.CLIMATE_ESA_CCI / "lst"
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- steps ----------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
failed_months = []
for year in range(START_YEAR, END_YEAR + 1):
    for month in range(1, 13):
        output_path = OUTPUT_DIR / f"esacci_lst_iberia_001deg_{year}{month:02d}.nc"
        if output_path.exists():
            continue
        print(f"{year}-{month:02d}", flush=True)

        try:
            parts = {}
            for overpass in ["DAY", "NIGHT"]:
                file_name = f"ESACCI-LST-L3S-LST-IRCDR_-0.01deg_1MONTHLY_{overpass}-{year}{month:02d}01000000-fv3.00.nc"
                box = read_iberia_box(f"{FOLDER}/{year}/{month:02d}/{file_name}", VARIABLES)
                check_box(box, N_LAT, N_LON)
                for variable in VARIABLES:
                    parts[f"{variable}_{overpass.lower()}"] = box[variable]
                sensor = box.attrs.get("sensor", "?")
        except Exception as error:
            print(f"  FAILED: {error}", flush=True)
            failed_months.append(f"{year}-{month:02d}")
            continue

        output = xr.Dataset(parts)
        output.attrs = {"source": f"ESA LST_cci L3S IRCDR v3.00 monthly, cut to Iberia by download_lst_cci.py",
                        "sensor": sensor}
        encoding = {}
        for name in output.data_vars:
            encoding[name] = COMPRESSION
        temp_path = output_path.with_name(output_path.name + ".part")
        output.to_netcdf(temp_path, encoding=encoding)
        temp_path.replace(output_path)

# Checks: every month is there
missing = []
for year in range(START_YEAR, END_YEAR + 1):
    for month in range(1, 13):
        if not (OUTPUT_DIR / f"esacci_lst_iberia_001deg_{year}{month:02d}.nc").exists():
            missing.append(f"{year}-{month:02d}")
print(f"\nmonths saved: {180 - len(missing)} of 180")
if missing:
    print("missing (run again to retry):", missing)
