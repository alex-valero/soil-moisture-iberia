"""
Maps of the slope of the STL trend of the E-OBS monthly series (precipitation rr, mean temperature tg,
maximum temperature tx), in the same way as the soil moisture maps (05_stl/plot_stl_slopes.py).

For each variable, 6 figures = 2 slope estimators x 3 ways of handling the year 2010:
  estimators : "theilsen" (Theil-Sen) and "ols" (least-squares line)
  periods    : "2010-2024"      existing STL trend, slope fitted over 2010-2024
               "2011-2024_fit"  existing STL trend (computed with 2010), slope fitted over 2011-2024
               "2011-2024_stl"  STL recomputed with 2011-2024 only (in memory, not saved), slope 2011-2024
Each figure: one map per trend window (1, 3, 5, 7 years).

Choices (decided on 10-nov-2026):
  - Slopes per decade, as for soil moisture. Precipitation in mm per year per decade (slope of the mean
    daily rate in mm/day per decade x 365.25); temperature in degrees C per decade.
  - Colour scale: symmetric, 98th percentile of |slope|, shared by the 6 figures of each variable.
  - Precipitation maps: the 56 pixels flagged as far from every rain gauge (make_eobs_station_flag.py)
    are marked with a black dot. Not on the temperature maps.
  - Colours: brown = less precipitation, green = more (as soil moisture); blue = cooling, red = warming.

Output: figures\\climate\\stl_slopes\\eobs_<var>_stl_trend_slopes_<estimator>_<period>.png
It prints the colour limits and the figures saved. Descriptive only: no significance is computed.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\04_stl\\plot_eobs_stl_slopes.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years, window_name  # noqa: E402
from stl_tools.results import load_stl_cube, verify_stl_cube  # noqa: E402
from stl_tools.slopes import slope_map  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["rr", "tg", "tx"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
ESTIMATORS = ["theilsen", "ols"]
PERIODS = ["2010-2024", "2011-2024_fit", "2011-2024_stl"]
DAYS_PER_YEAR = 365.25            # rr: mm/day per decade -> mm per year per decade
UNIT_FACTOR = {"rr": DAYS_PER_YEAR, "tg": 1.0, "tx": 1.0}
UNITS = {"rr": "mm per year per decade", "tg": "°C per decade", "tx": "°C per decade"}
VARIABLE_LABEL = {"rr": "precipitation", "tg": "mean temperature", "tx": "maximum temperature"}
COLOUR_MAP = {"rr": "BrBG", "tg": "RdBu_r", "tx": "RdBu_r"}
MARK_FLAGGED = {"rr": True, "tg": False, "tx": False}
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "stl_slopes"
ESTIMATOR_LABEL = {"theilsen": "Theil-Sen", "ols": "least-squares"}
PERIOD_LABEL = {"2010-2024": "2010-2024",
                "2011-2024_fit": "2011-2024 (STL with 2010, fit without 2010)",
                "2011-2024_stl": "2011-2024 (STL recomputed without 2010)"}

mask = load_mask()
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1

for var in VARIABLES:
    # ---------------- 1. STL trends ----------------
    # trends[years]: saved STL trend (2010-2024); trends_2011[years]: STL recomputed with 2011-2024
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        cube = apply_mask(ds[var].astype("float64").load(), mask)
    cube_2011 = cube.sel(time=slice("2011-01-01", None))
    trends = {}
    trends_2011 = {}
    for years in TREND_WINDOWS_YEARS:
        path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{years:g}y.nc"
        trends[years] = load_stl_cube(str(path))["trend"]
        decomposition = stl_cube(cube_2011, trend_window_from_years(years))
        verify_stl_cube(decomposition, cube_2011)
        trends_2011[years] = decomposition["trend"]

    # ---------------- 2. Slope maps, in the units of the figures ----------------
    slopes = {}   # slopes[(estimator, period, years)] -> (lat, lon) DataArray
    for estimator in ESTIMATORS:
        for years in TREND_WINDOWS_YEARS:
            factor = UNIT_FACTOR[var]
            slopes[(estimator, "2010-2024", years)] = slope_map(trends[years], estimator) * factor
            slopes[(estimator, "2011-2024_fit", years)] = slope_map(trends[years], estimator,
                                                                    start="2011-01-01") * factor
            slopes[(estimator, "2011-2024_stl", years)] = slope_map(trends_2011[years], estimator) * factor

    # ---------------- 3. Colour scale shared by the 6 figures of this variable ----------------
    all_values = []
    for key in slopes:
        all_values.append(slopes[key].values)
    limit = float(np.nanpercentile(np.abs(np.stack(all_values)), 98))
    print(f"{var}: colour limit +-{limit:.3f} {UNITS[var]}")

    # ---------------- 4. Figures ----------------
    if MARK_FLAGGED[var]:
        flag_for_maps = flagged
    else:
        flag_for_maps = None
    for estimator in ESTIMATORS:
        for period in PERIODS:
            maps_by_window = {}
            for years in TREND_WINDOWS_YEARS:
                maps_by_window[window_name(years)] = slopes[(estimator, period, years)]
            title = (f"E-OBS {VARIABLE_LABEL[var]}: {ESTIMATOR_LABEL[estimator]} slope of the STL trend, "
                     f"{PERIOD_LABEL[period]}")
            path = plots_soil_moisture_vs_climate.plot_slope_maps_by_window(
                maps_by_window, limit, title, UNITS[var],
                str(OUT_DIR / f"eobs_{var}_stl_trend_slopes_{estimator}_{period}.png"),
                cmap=COLOUR_MAP[var], flagged=flag_for_maps,
                flagged_label="pixels >= 60 km from every rain gauge in some year 2011-2024")
            print("  saved:", path)
