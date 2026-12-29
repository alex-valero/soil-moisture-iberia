"""
Spatial correlation between the slope map of the STL trend of each E-OBS variable (precipitation rr,
mean temperature tg, maximum temperature tx) and the slope map of the STL trend of soil moisture
(ERA5-Land and ESA CCI GAPFILLED). It puts in numbers how much the map of where the soil dries or wets
looks like the map of where it rains less or warms more.

Choices (decided on 10-nov-2026):
  - Trend window 5 years (61 months), the main one.
  - Theil-Sen slope per decade (stl_tools/slopes.py), as in the slope maps.
  - Two periods: "2010-2024" (saved STL trends) and "2011-2024_stl" (STL recomputed without 2010, in
    memory, for both soil moisture and climate).
  - Pearson and Spearman correlation over the pixels with data in every map (981), and again without
    the 56 pixels flagged as far from every rain gauge (make_eobs_station_flag.py), for every pair, so
    that all pairs use the same pixels.
Descriptive only: no significance (neighbouring pixels are not independent).

Output:
    Data\\climate\\processed\\slope_map_correlations_5y.csv
    figures\\climate\\stl_slopes\\slope_scatter_rr_vs_soil_moisture_5y.png
                                  (precipitation slope vs soil moisture slope, pixel by pixel)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\compare_slope_maps.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from climate.compare import spatial_correlation  # noqa: E402
from climate.trends import slopes_for_both_periods  # noqa: E402
from stl_tools.data import PRODUCTS, apply_mask, load_cube, load_mask  # noqa: E402
from stl_tools.decompose import trend_window_from_years  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
TREND_WINDOW_YEARS = 5
ESTIMATOR = "theilsen"
PERIODS = ["2010-2024", "2011-2024_stl"]
SOIL_MOISTURE_PRODUCTS = ["era5", "cci"]
CLIMATE_VARIABLES = ["rr", "tg", "tx"]
CLIMATE_LABEL = {"rr": "E-OBS precipitation", "tg": "E-OBS mean temperature", "tx": "E-OBS maximum temperature"}
CLIMATE_FACTOR = {"rr": 365.25, "tg": 1.0, "tx": 1.0}     # rr: mm/day -> mm per year (per decade)
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
CSV_PATH = config.CLIMATE_PROCESSED / "slope_map_correlations_5y.csv"
FIGURE_PATH = config.FIGURES_DIR / "climate" / "stl_slopes" / "slope_scatter_rr_vs_soil_moisture_5y.png"
PERIOD_LABEL = {"2010-2024": "2010-2024", "2011-2024_stl": "2011-2024 (STL recomputed without 2010)"}


# ---------------- 1. Slope maps ----------------
mask = load_mask()
trend_window = trend_window_from_years(TREND_WINDOW_YEARS)
slopes = {}   # slopes[name][period] -> 2D array

for product in SOIL_MOISTURE_PRODUCTS:
    cube = load_cube(product, mask)
    saved_trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    slopes[product] = slopes_for_both_periods(cube, saved_trend, trend_window, ESTIMATOR)

for var in CLIMATE_VARIABLES:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        cube = apply_mask(ds[var].astype("float64").load(), mask)
    path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{TREND_WINDOW_YEARS}y.nc"
    saved_trend = load_stl_cube(str(path))["trend"]
    both = slopes_for_both_periods(cube, saved_trend, trend_window, ESTIMATOR)
    slopes[var] = {}
    for period in PERIODS:
        slopes[var][period] = both[period] * CLIMATE_FACTOR[var]

# ---------------- 2. Pixels ----------------
all_pixels = mask.values.copy()
for name in slopes:
    for period in PERIODS:
        all_pixels = all_pixels & np.isfinite(slopes[name][period])
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1
pixel_sets = {"all": all_pixels, "without flagged": all_pixels & ~flagged}
print(f"pixels: all {int(all_pixels.sum())}, without flagged {int(pixel_sets['without flagged'].sum())}")

# ---------------- 3. Correlations ----------------
rows = []
print(f"\nSpatial correlation of the Theil-Sen slope maps of the STL trend ({TREND_WINDOW_YEARS} years)")
for var in CLIMATE_VARIABLES:
    for product in SOIL_MOISTURE_PRODUCTS:
        for period in PERIODS:
            for set_name in pixel_sets:
                pearson, spearman, n = spatial_correlation(slopes[var][period], slopes[product][period],
                                                           pixel_sets[set_name])
                rows.append({"climate_variable": var, "soil_moisture": product, "period": period,
                             "pixels": set_name, "n_pixels": n, "pearson": round(pearson, 3),
                             "spearman": round(spearman, 3)})
                print(f"  {var} vs {product:4s} {period:14s} {set_name:16s} n={n:4d}  "
                      f"Pearson {pearson:+.2f}  Spearman {spearman:+.2f}")

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
print("\nsaved:", CSV_PATH)

# ---------------- 4. Scatter: precipitation slope vs soil moisture slope ----------------
panels = []
for period in PERIODS:
    row_panels = []
    for product in SOIL_MOISTURE_PRODUCTS:
        row_panels.append({"title": f"{PRODUCTS[product]['label']}, {PERIOD_LABEL[period]}",
                           "x": slopes["rr"][period][all_pixels],
                           "y": slopes[product][period][all_pixels],
                           "flagged": flagged[all_pixels]})
    panels.append(row_panels)
print("saved:", plots_soil_moisture_vs_climate.plot_slope_scatter(
    panels, "E-OBS precipitation slope (mm per year per decade)", "soil moisture slope (mÂ³ mâ»Â³ per decade)",
    f"Theil-Sen slope of the STL trend ({TREND_WINDOW_YEARS} years), pixel by pixel",
    str(FIGURE_PATH)))
