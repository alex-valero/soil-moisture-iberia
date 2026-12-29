"""
Cut the E-OBS files (downloaded by download_eobs.py) to the 0.25 deg analysis grid and to 2010-2024.

No regridding is needed: the centres of the E-OBS 0.25 deg grid (.125, .375, .625, .875) are the
same as those of the CCI grid used for the analysis (checked on 4-nov-2026 with the elevation file:
the 33 latitudes and 56 longitudes of the Iberia mask are all E-OBS grid points). The grid is taken
from the Iberia mask, so the result has exactly the same lat/lon as the soil moisture files.

Changes made to match the other files of the project:
    - latitude/longitude are renamed lat/lon;
    - latitude goes from north to south (descending), as in CCI and ERA5-Land (E-OBS is ascending).
The values are not changed. The mask is NOT applied (cells outside Iberia are kept, as in the daily
soil moisture files); the checks count how many of the 1000 mask pixels have data.

Output (one daily file per variable):
    Data\\climate\\processed\\eobs_rr_daily_2010_2024.nc          precipitation, ensemble mean
    Data\\climate\\processed\\eobs_rr_spread_daily_2010_2024.nc   precipitation, ensemble spread
    Data\\climate\\processed\\eobs_tg_daily_2010_2024.nc          mean temperature
    Data\\climate\\processed\\eobs_tx_daily_2010_2024.nc          maximum temperature

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\02_processing\\crop_eobs.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py, which is in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ---------------- settings ----------------
VERSION = "v34.0e"
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"
N_DAYS = 5479                     # days from 2010-01-01 to 2024-12-31
# output name -> input file
FILES = {
    "eobs_rr_daily_2010_2024.nc": f"rr_ens_mean_0.25deg_reg_{VERSION}.nc",
    "eobs_rr_spread_daily_2010_2024.nc": f"rr_ens_spread_0.25deg_reg_{VERSION}.nc",
    "eobs_tg_daily_2010_2024.nc": f"tg_ens_mean_0.25deg_reg_{VERSION}.nc",
    "eobs_tx_daily_2010_2024.nc": f"tx_ens_mean_0.25deg_reg_{VERSION}.nc",
}
# physically possible range of each variable, for the checks
VALID_RANGE = {
    "rr": (0.0, 500.0),           # mm per day
    "tg": (-30.0, 45.0),          # degrees C
    "tx": (-25.0, 50.0),          # degrees C
}
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- steps ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
grid_lat = mask_file["lat"].values        # north to south
grid_lon = mask_file["lon"].values
iberia = mask_file["iberia_mask"].values == 1
assert iberia.sum() == 1000

config.CLIMATE_PROCESSED.mkdir(parents=True, exist_ok=True)
for output_name, input_name in FILES.items():
    print(f"\n{input_name} -> {output_name}")
    source = xr.open_dataset(config.RAW_EOBS_DIR / input_name, chunks={"time": 365})
    data_names = list(source.data_vars)
    assert len(data_names) == 1, f"expected one variable, found {data_names}"
    variable = data_names[0]

    # 1. Rename to lat/lon, keep 2010-2024 and pick exactly the points of the analysis grid
    data = source[variable].rename({"latitude": "lat", "longitude": "lon"})
    data = data.sel(time=slice(START_DATE, END_DATE))
    data = data.sel(lat=grid_lat, lon=grid_lon, method="nearest", tolerance=0.001)
    data = data.load()

    # 2. Checks before saving
    assert data.sizes["time"] == N_DAYS, f"{data.sizes['time']} days instead of {N_DAYS}"
    assert np.allclose(data["lat"].values, grid_lat) and np.allclose(data["lon"].values, grid_lon)
    values = data.values                                  # (time, lat, lon)
    has_data = np.isfinite(values)
    pixels_always = int(np.sum(has_data.all(axis=0) & iberia))
    pixels_never = int(np.sum(~has_data.any(axis=0) & iberia))
    print(f"  variable '{variable}', units '{data.attrs.get('units', '?')}', {data.sizes['time']} days")
    print(f"  mask pixels with data every day: {pixels_always} of 1000; with no data at all: {pixels_never}")
    days_without_data = int(np.sum(~has_data[:, iberia].any(axis=1)))
    print(f"  days with no data in any mask pixel: {days_without_data}")
    print(f"  min {np.nanmin(values):.2f}, max {np.nanmax(values):.2f}")
    if output_name != "eobs_rr_spread_daily_2010_2024.nc":
        low, high = VALID_RANGE[variable]
        assert np.nanmin(values) >= low and np.nanmax(values) <= high, "value out of the physical range"

    # 3. Save
    data.attrs["source"] = f"E-OBS {VERSION}, {input_name}, cut to the 0.25 deg Iberia grid by crop_eobs.py"
    output = data.to_dataset(name=variable)
    output.to_netcdf(config.CLIMATE_PROCESSED / output_name, encoding={variable: COMPRESSION})
    print("  saved:", config.CLIMATE_PROCESSED / output_name)
