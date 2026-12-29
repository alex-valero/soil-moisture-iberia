"""
Maps of the Theil-Sen slope of the STL trend of the long series (1991-2024), for three periods measured on
the SAME STL trend: 1991-2024, 1991-2009 and 2010-2024 (decided on 30-nov-2026).

Why: is the drying of the south in 2010-2024 something new, or did it already happen before 2010? Measuring
the three periods on one STL of 1991-2024 makes the maps comparable, and 2010 is no longer the edge of the
series (in the 2010-2024 STL the trend of 2010 was the least reliable part).

Choices (30-nov-2026):
  - STL of 1991-2024 already computed (05_stl/run_stl_1991_2024.py), windows 1 and 5 years, both products.
  - Theil-Sen slope only (no significance test), per decade, m3/m3 (stl_tools/slopes.py).
  - One figure per window: one row per product, one column per period. The SAME colour scale in the two
    figures (symmetric, 98th percentile of |slope| over all 12 maps, as in plot_stl_slopes.py).

Output:
    figures\\stl\\03_long_series\\stl_trend_slopes_theilsen_1991_2024_<window>.png
    figures\\stl\\03_long_series\\thesis_stl_trend_slopes_theilsen_1991_2024_5y.png  (thesis, Section 4.5:
    5-year window, without the title, 17-dec-2026)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\plot_stl_slopes_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools import plots  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube  # noqa: E402
from stl_tools.slopes import slope_map  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 5]
ESTIMATOR = "theilsen"
PERIODS = {                                # label: (first day, last day) of the fit
    "1991-2024": ("1991-01-01", "2024-12-31"),
    "1991-2009": ("1991-01-01", "2009-12-31"),
    "2010-2024": ("2010-01-01", "2024-12-31"),
}
OUT_DIR = config.FIGURES_DIR / "stl" / "03_long_series"
THESIS_WINDOW_YEARS = 5                    # window of the thesis figure (Section 4.5)

# ---------------- 1. Slopes of the long STL trend ----------------
slopes = {}   # slopes[(product, years, period)] -> (lat, lon) DataArray, m3/m3 per decade
for product in PRODUCTS_TO_RUN:
    for years in TREND_WINDOWS_YEARS:
        path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{years}y.nc"
        trend = load_stl_cube(str(path))["trend"]
        for period in PERIODS:
            start, end = PERIODS[period]
            slopes[(product, years, period)] = slope_map(trend, ESTIMATOR, start=start, end=end)

# ---------------- 2. One colour scale for all maps ----------------
all_slopes = []
for key in slopes:
    all_slopes.append(slopes[key].values)
limit = float(np.nanpercentile(np.abs(np.stack(all_slopes)), 98))
print(f"colour limit: +-{limit:.4f} m3/m3 per decade")

# ---------------- 3. Checks: number of pixels and median slope of each map ----------------
for key in slopes:
    values = slopes[key].values
    n_pixels = int(np.isfinite(values).sum())
    print(f"{key[0]} {window_name(key[1])} {key[2]}: {n_pixels} pixels, median slope "
          f"{np.nanmedian(values):+.4f} m3/m3 per decade")
    if n_pixels != 1000:
        raise ValueError("expected 1000 pixels in each map")

# ---------------- 4. Figures ----------------
for years in TREND_WINDOWS_YEARS:
    maps = {}
    for product in PRODUCTS_TO_RUN:
        maps[PRODUCTS[product]["label"]] = {}
        for period in PERIODS:
            maps[PRODUCTS[product]["label"]][period] = slopes[(product, years, period)]
    title = (f"Theil-Sen slope of the STL trend ({window_name(years)} window) of the 1991-2024 series, "
             f"measured over three periods of the same trend")
    path = plots.plot_slope_maps(maps, None, limit, None, title, None,
                                 str(OUT_DIR / f"stl_trend_slopes_theilsen_1991_2024_{years}y.png"))
    print("saved:", path)
    if years == THESIS_WINDOW_YEARS:
        path = plots.plot_slope_maps(maps, None, limit, None, title, None,
                                     str(OUT_DIR / f"thesis_stl_trend_slopes_theilsen_1991_2024_{years}y.png"),
                                     show_title=False)
        print("saved:", path)
