"""
Download (cut to Iberia) the ESA CCI burned area, monthly grid at 0.25 deg, from two products:
    MODIS      FireCCI51, version 5.1, 2010-2022 (MODIS 250 m burned pixels gridded to 0.25 deg)
    Sentinel3  FireCCIS311 (Sentinel-3 SYN), version 1.1, 2019-2024 (300 m pixels gridded to 0.25 deg)
Together they cover 2010-2024 and they overlap in 2019-2022; how to join them is decided after
comparing them in the overlap. Months that are not on the server are kept as NaN and listed in the
attribute "missing_months" (seen on 4-nov-2026: MODIS October-December 2019 are missing).

The 0.25 deg grid of the fire products has the same cell centres as the analysis grid (.125, .375, ...),
so the box is exactly our 33 x 56 grid; no regridding.

Variables kept: burned_area (m2 burned in the cell during the month), standard_error (m2),
fraction_of_burnable_area and fraction_of_observed_area (0-1).

Output (one file per product):
    Data\\climate\\esa_cci\\fire\\esacci_fire_modis_v5.1_iberia_2010_2022.nc
    Data\\climate\\esa_cci\\fire\\esacci_fire_sentinel3_v1.1_iberia_2019_2024.nc

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\08_climate\\01_download\\download_fire_cci.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.esa_cci import check_box, read_iberia_box, remote_file_exists  # noqa: E402

# ---------------- settings ----------------
# product name -> (folder, file name pattern, first year, last year, output file)
PRODUCTS = {
    "modis": ("fire/data/burned_area/MODIS/grid/v5.1", "{date}-ESACCI-L4_FIRE-BA-MODIS-fv5.1.nc",
              2010, 2022, "esacci_fire_modis_v5.1_iberia_2010_2022.nc"),
    "sentinel3": ("fire/data/burned_area/Sentinel3_SYN/grid/v1.1", "{date}-ESACCI-L4_FIRE-BA-SYN-fv1.1.nc",
                  2019, 2024, "esacci_fire_sentinel3_v1.1_iberia_2019_2024.nc"),
}
VARIABLES = ["burned_area", "standard_error", "fraction_of_burnable_area", "fraction_of_observed_area"]
N_LAT = 33
N_LON = 56
OUTPUT_DIR = config.CLIMATE_ESA_CCI / "fire"
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- steps ----------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for product, (folder, pattern, first_year, last_year, output_name) in PRODUCTS.items():
    output_path = OUTPUT_DIR / output_name
    if output_path.exists():
        print(f"{product}: already downloaded, skipped")
        continue

    months = []
    missing_months = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            print(f"{product} {year}-{month:02d}", flush=True)
            file_name = pattern.format(date=f"{year}{month:02d}01")
            relative_path = f"{folder}/{year}/{file_name}"
            if not remote_file_exists(relative_path):
                # Not on the server (seen on 4-nov-2026: MODIS Oct-Dec 2019): keep the month as NaN
                print("    not on the server: month kept as NaN", flush=True)
                missing_months.append(f"{year}-{month:02d}")
                empty = months[-1].copy(deep=True)
                for name in VARIABLES:
                    empty[name] = empty[name].where(False)
                empty["time"] = [np.datetime64(f"{year}-{month:02d}-01", "ns")]
                months.append(empty)
                continue
            box = read_iberia_box(relative_path, VARIABLES)
            check_box(box, N_LAT, N_LON)
            months.append(box)

    output = xr.concat(months, dim="time")
    if missing_months:
        output.attrs["missing_months"] = ", ".join(missing_months)
    else:
        output.attrs["missing_months"] = "none"
    print(f"{product}: months not on the server (NaN): {missing_months}")
    n_months = 12 * (last_year - first_year + 1)
    assert output.sizes["time"] == n_months, f"{output.sizes['time']} months instead of {n_months}"
    output.attrs["source"] = f"ESA Fire_cci {product} grid ({folder}), cut to Iberia by download_fire_cci.py"
    encoding = {}
    for name in output.data_vars:
        encoding[name] = COMPRESSION
    output.to_netcdf(output_path, encoding=encoding)
    print(f"saved: {output_path} ({n_months} months)")
