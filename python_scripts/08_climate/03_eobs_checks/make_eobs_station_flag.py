"""
Flag of the pixels where E-OBS precipitation is not reliable because the rain gauges are far away.

compare_precipitation_by_station_distance.py showed that, in the pixels that become very far from
every rain gauge (>= 60 km), the ratio E-OBS / ERA5-Land rises (median +0.13 with respect to 2010),
while it does not change where the gauges are near. Those pixels are kept, but flagged, and every
analysis with E-OBS is repeated with and without them (decided on 10-nov-2026).

Flag (fixed in time): pixel of the Iberia mask whose distance to the nearest active
rain gauge of the E-OBS v34.0e station list is >= 60 km in at least one year of 2011-2024 (worst year;
2010 is left out because it is the reference year with the dense network, as in the comparison script).
Distances: climate/stations.py, same station box as plot_station_distance.py.

Output:
    Data\\climate\\processed\\eobs_far_from_stations_mask.nc   (variable `far_from_stations`, 1 = flagged)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\03_eobs_checks\\make_eobs_station_flag.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.stations import distance_by_year, read_station_list, worst_distance  # noqa: E402

# ---------------- settings ----------------
STATION_LIST = config.RAW_EOBS_DIR / "stations_info_rr_v34.0e.txt"
STATION_BOX = (33.0, 47.0, -13.0, 8.0)   # as in plot_station_distance.py
YEARS = list(range(2011, 2025))          # worst year over 2011-2024
THRESHOLD_KM = 60.0
OUT_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"

# ---------------- 1. Distances ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
lat = mask_file["lat"].values
lon = mask_file["lon"].values
in_mask = mask_file["iberia_mask"].values == 1
country = mask_file["country"].values

lat_min, lat_max, lon_min, lon_max = STATION_BOX
stations = read_station_list(STATION_LIST, lat_min, lat_max, lon_min, lon_max)
distances = distance_by_year(lat, lon, stations, YEARS)
largest = worst_distance(distances, YEARS)

# ---------------- 2. Flag ----------------
flag = in_mask & (largest >= THRESHOLD_KM)

flag_array = xr.DataArray(flag.astype("int8"), dims=["lat", "lon"], coords={"lat": lat, "lon": lon})
flag_array.attrs = {
    "long_name": "pixel far from every E-OBS rain gauge in at least one year",
    "flag_values": "0 = not flagged (or outside the mask), 1 = flagged",
    "definition": f"distance to the nearest active rr station of E-OBS v34.0e >= {THRESHOLD_KM:.0f} km "
                  f"in at least one year {YEARS[0]}-{YEARS[-1]}",
}
dataset = xr.Dataset({"far_from_stations": flag_array})
dataset.attrs = {
    "source": "stations_info_rr_v34.0e.txt (ECA&D); script 08_climate/03_eobs_checks/make_eobs_station_flag.py",
    "note": "a station counts as active in a year if its start-stop period touches the year (gaps unknown)",
}

# ---------------- 3. Checks and save ----------------
assert not np.any(flag & ~in_mask), "flag outside the mask"
print(f"flagged pixels: {int(flag.sum())} of {int(in_mask.sum())}")
for name in ["Spain", "Portugal", "Andorra", "Gibraltar"]:
    print(f"  {name}: {int((flag & (country == name)).sum())}")

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
dataset.to_netcdf(OUT_PATH)
print("saved:", OUT_PATH)
