"""
Do soil moisture and the climate variables have trends in the same direction? Each pixel is classified
by the sign of the slope of the STL trend (5 years, Theil-Sen, per decade) of soil moisture (ERA5-Land,
ESA CCI GAPFILLED) and of the E-OBS precipitation or maximum temperature:
    both down / both up / soil moisture up and climate down / soil moisture down and climate up
(the sign of the product of the two slopes, split by which one goes up).

Choices (decided on 10-nov-2026):
  - Slopes: those of the slope maps, 5-year window, Theil-Sen; two versions, 2010-2024 and STL
    recomputed without 2010.
  - Two ways of handling slopes close to zero, side by side:
      "no_threshold": only the sign counts.
      "flat20"      : a pixel is "flat" when |slope| of either variable is below the 20th percentile of
                      |slope| of that variable over the pixels (same rule for every variable, whatever
                      its units). The 20 % is our choice, not a test: it depends on the data.
  - Pixels: those of the mask with E-OBS data (981); the 56 pixels far from every rain gauge are marked
    on the precipitation maps.
Descriptive only.

Output: figures\\climate\\stl_slopes\\slope_sign_agreement_5y_<version>_<threshold>.png
It prints the flat limits and the percentage of pixels in each class.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_slope_sign_agreement.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from climate.trends import (BOTH_DOWN, BOTH_UP, FLAT, SOIL_DOWN_CLIMATE_UP, SOIL_UP_CLIMATE_DOWN,  # noqa: E402
                            flat_limit, sign_agreement_classes, slopes_for_both_periods)
from stl_tools.data import apply_mask, load_cube, load_mask  # noqa: E402
from stl_tools.decompose import trend_window_from_years  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
TREND_WINDOW_YEARS = 5
ESTIMATOR = "theilsen"
VERSIONS = ["2010-2024", "2011-2024_stl"]
VERSION_LABEL = {"2010-2024": "2010-2024", "2011-2024_stl": "2011-2024 (STL recomputed without 2010)"}
THRESHOLDS = {"no_threshold": None, "flat20": 20.0}     # percentile of |slope| below which a pixel is flat
THRESHOLD_LABEL = {"no_threshold": "sign only",
                   "flat20": "flat = |slope| below the 20th percentile of that variable"}
SOIL_MOISTURE_PRODUCTS = ["era5", "cci"]
SOIL_LABEL = {"era5": "ERA5-Land SM", "cci": "CCI SM"}
CLIMATE_VARIABLES = ["rr", "tx"]
CLIMATE_LABEL = {"rr": "precipitation", "tx": "max. temperature"}
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "stl_slopes"

# Legend text of each class, by climate variable
CLASS_LABELS = {}
for var, up_word, down_word in [("rr", "rain up", "rain down"), ("tx", "warming", "cooling")]:
    CLASS_LABELS[CLIMATE_LABEL[var]] = {
        BOTH_DOWN: f"SM down, {down_word}",
        BOTH_UP: f"SM up, {up_word}",
        SOIL_UP_CLIMATE_DOWN: f"SM up, {down_word}",
        SOIL_DOWN_CLIMATE_UP: f"SM down, {up_word}",
        FLAT: "flat (either)",
    }

# ---------------- 1. Slope maps ----------------
mask = load_mask()
lat = mask["lat"].values
lon = mask["lon"].values
trend_window = trend_window_from_years(TREND_WINDOW_YEARS)
slopes = {}   # slopes[name][version] -> 2D array (units do not matter here: only signs and percentiles)

for product in SOIL_MOISTURE_PRODUCTS:
    saved = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    slopes[product] = slopes_for_both_periods(load_cube(product, mask), saved, trend_window, ESTIMATOR)
for var in CLIMATE_VARIABLES:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        cube = apply_mask(ds[var].astype("float64").load(), mask)
    saved = load_stl_cube(str(config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{TREND_WINDOW_YEARS}y.nc"))["trend"]
    slopes[var] = slopes_for_both_periods(cube, saved, trend_window, ESTIMATOR)

pixels = mask.values.copy()
for name in slopes:
    for version in VERSIONS:
        pixels = pixels & np.isfinite(slopes[name][version])
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1
print(f"pixels: {int(pixels.sum())}")

# ---------------- 2. Classes and figures ----------------
for version in VERSIONS:
    for threshold_name in THRESHOLDS:
        percentile = THRESHOLDS[threshold_name]
        limits = {}
        for name in slopes:
            if percentile is None:
                limits[name] = 0.0
            else:
                limits[name] = flat_limit(slopes[name][version], pixels, percentile)
        if percentile is not None:
            print(f"\n{version}, flat limits (|slope| per decade): " +
                  ", ".join(f"{name} {limits[name]:.4g}" for name in slopes))

        maps = {}
        print(f"\n{version}, {threshold_name}: % of pixels per class")
        for product in SOIL_MOISTURE_PRODUCTS:
            maps[SOIL_LABEL[product]] = {}
            for var in CLIMATE_VARIABLES:
                classes = sign_agreement_classes(slopes[product][version], slopes[var][version], pixels,
                                                 limits[product], limits[var])
                maps[SOIL_LABEL[product]][CLIMATE_LABEL[var]] = classes
                line = f"  {SOIL_LABEL[product]:13s} vs {CLIMATE_LABEL[var]:17s}"
                for k in [BOTH_DOWN, BOTH_UP, SOIL_UP_CLIMATE_DOWN, SOIL_DOWN_CLIMATE_UP, FLAT]:
                    share = 100.0 * int((classes == k).sum()) / int(pixels.sum())
                    line = line + f" | {CLASS_LABELS[CLIMATE_LABEL[var]][k]} {share:.0f} %"
                print(line)

        title = (f"Direction of the Theil-Sen slopes of the STL trend ({TREND_WINDOW_YEARS} years), "
                 f"{VERSION_LABEL[version]}; {THRESHOLD_LABEL[threshold_name]}")
        print("saved:", plots_soil_moisture_vs_climate.plot_sign_agreement_maps(
            lat, lon, maps, CLASS_LABELS, title,
            str(OUT_DIR / f"slope_sign_agreement_{TREND_WINDOW_YEARS}y_{version}_{threshold_name}.png"),
            flagged=flagged, flagged_columns=[CLIMATE_LABEL["rr"]],
            flagged_label="pixels >= 60 km from every rain gauge in some year 2011-2024"))
