"""
Where is the E-OBS precipitation far from any rain gauge, and how does that change from year to year?

E-OBS interpolates the station series of ECA&D, so a pixel far from every active station is mostly
interpolation. For each pixel of the Iberia mask and each year 2010-2024, the distance (great circle,
from the pixel centre) to the nearest rain gauge (rr) of the E-OBS v34.0e station list that is active
in that year. Idea taken from Fig. 1c of Overeem et al. (2024), HESS 28, 649-668,
doi:10.5194/hess-28-649-2024 (distance to the nearest ECA&D gauge).

Choices (decided on 9-nov-2026):
    - only precipitation (rr); the temperature networks are almost the same;
    - a station is active in a year if its period (start to stop) touches that year; the list has no
      information on gaps, so this is optimistic;
    - colour scale of the maps 0-80 km, as in the paper;
    - stations of every country inside a box around Iberia (France, Morocco, ... included): for a
      pixel near a border the nearest station can be on the other side, and E-OBS uses it too.
The change map compares 2012 with 2010: 2012 is the year with fewest stations in mainland Portugal.

Printed numbers include the active stations per year in Spain and Portugal (table of the thesis).

Output (only figures; numbers are printed):
    figures\\climate\\eobs_stations\\distance_to_nearest_rr_station_by_year.png
    figures\\climate\\eobs_stations\\distance_to_nearest_rr_station_summary.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\03_eobs_checks\\plot_station_distance.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_eobs_checks  # noqa: E402
from climate.stations import active_in_year, nearest_station_distance, read_station_list  # noqa: E402

# ---------------- settings ----------------
STATION_LIST = config.RAW_EOBS_DIR / "stations_info_rr_v34.0e.txt"
YEARS = list(range(2010, 2025))
STATION_BOX = (33.0, 47.0, -13.0, 8.0)   # lat_min, lat_max, lon_min, lon_max: Iberia + ~3 deg margin
MAX_KM = 80.0                            # top of the colour scale of the maps
CHANGE_YEARS = (2010, 2012)              # change map: from 2010 to 2012
REGIONS = ["Spain", "Portugal"]
OUT_DIR = config.FIGURES_DIR / "climate" / "eobs_stations"

# ---------------- 1. Grid, mask and stations ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
lat = mask_file["lat"].values
lon = mask_file["lon"].values
iberia = mask_file["iberia_mask"].values == 1
country = mask_file["country"].values
assert iberia.sum() == 1000

lat_min, lat_max, lon_min, lon_max = STATION_BOX
stations = read_station_list(STATION_LIST, lat_min, lat_max, lon_min, lon_max)
print(f"stations in the box: {len(stations['lat'])}")

# ---------------- 2. Distance to the nearest active station, each year ----------------
distance_by_year = {}
stations_by_year = {}
median_by_region = {}
p90_by_region = {}
for region in REGIONS:
    median_by_region[region] = []
    p90_by_region[region] = []

print("\nyear  stations  | median distance (km) Spain Portugal | 90th percentile Spain Portugal")
for year in YEARS:
    active = active_in_year(stations, year)
    distance = nearest_station_distance(lat, lon, stations["lat"][active], stations["lon"][active])
    distance = np.where(iberia, distance, np.nan)
    distance_by_year[year] = distance
    stations_by_year[year] = (stations["lat"][active], stations["lon"][active])

    for region in REGIONS:
        values = distance[iberia & (country == region)]
        median_by_region[region].append(np.median(values))
        p90_by_region[region].append(np.percentile(values, 90))
    print(f"{year} {int(active.sum()):8d}  | {median_by_region['Spain'][-1]:21.1f} "
          f"{median_by_region['Portugal'][-1]:8.1f} | {p90_by_region['Spain'][-1]:15.1f} "
          f"{p90_by_region['Portugal'][-1]:8.1f}")

# Checks: distances are finite and positive inside the mask, NaN outside
for year in YEARS:
    assert np.all(np.isfinite(distance_by_year[year][iberia])) and np.all(distance_by_year[year][iberia] >= 0)
    assert np.all(np.isnan(distance_by_year[year][~iberia]))

# Number of active stations per country and year (for the table of the thesis; same "active" criterion)
print("\nyear  active stations in SPAIN  PORTUGAL (country field of the station list)")
for year in YEARS:
    active = active_in_year(stations, year)
    n_spain = int((active & (stations["country"] == "SPAIN")).sum())
    n_portugal = int((active & (stations["country"] == "PORTUGAL")).sum())
    print(f"{year} {n_spain:24d} {n_portugal:9d}")

# ---------------- 3. Figures ----------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
title = "E-OBS v34.0e: distance from each pixel to the nearest active rain gauge (rr), 2010-2024"
print("\nsaved:", plots_eobs_checks.plot_station_distance_maps(lat, lon, distance_by_year, stations_by_year, MAX_KM, title,
                                                  str(OUT_DIR / "distance_to_nearest_rr_station_by_year.png")))

first_year, second_year = CHANGE_YEARS
change = distance_by_year[second_year] - distance_by_year[first_year]
change_title = f"Change of the distance to the nearest station, {first_year} → {second_year}"
title = "E-OBS v34.0e rain gauge network (rr) over the Iberia mask"
print("saved:", plots_eobs_checks.plot_station_distance_summary(YEARS, median_by_region, p90_by_region, lat, lon, change,
                                                   change_title, title,
                                                   str(OUT_DIR / "distance_to_nearest_rr_station_summary.png"),
                                                   show_title=False))   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
