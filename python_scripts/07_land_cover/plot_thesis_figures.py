"""
Figures of the land cover part of the thesis (Results, Section 4.4), with CORINE level 2 of 2018 and the
same inputs and settings as the working scripts of this folder (only the layout changes):
  1. Dominant class of each 0.25 deg pixel and its fraction (as plot_group_fractions.py), with only the
     classes that dominate some pixel in the legend. It shows how mixed the pixels are.
  2. STL trend curves of CCI soil moisture by class (as plot_trend_by_land_cover.py: 5-year window, a
     pixel enters a class if the class occupies >= 50 % of it, only classes with >= 10 pixels, centred
     curves), in two columns so that it fits in one page.
  3. The same curves with the nine groups of CCI Land Cover (2018), as a check with the other land cover
     product (added 16-dec-2026). In the curve figures the note under the panels is left
     out (the caption and the text say it).

Choice (decided on 14-dec-2026): only CORINE, and only CCI soil moisture for the curves, because
ERA5-Land has a fixed land cover, so it cannot show effects of the surface, and CORINE has the more
detailed classes.

Output:
    figures\\land_cover\\02_group_fractions\\thesis_dominant_class_corine_2018.png
    figures\\land_cover\\03_trend_by_group\\thesis_trend_cci_corine_5y_centred.png
    figures\\land_cover\\03_trend_by_group\\thesis_trend_cci_cci_lc_5y_centred.png
It prints how many pixels each class dominates, how mixed the pixels are, and the pixels of each class
in the curves.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\plot_thesis_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from land_cover import plots  # noqa: E402
from land_cover.curves import group_trend_curves  # noqa: E402
from land_cover.data import read_iberia_mask  # noqa: E402
from land_cover.fractions import CCI_FRACTIONS_FILE, CORINE_FRACTIONS_FILE, dominant_group  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
MINIMUM_FRACTION = 0.5
MINIMUM_PIXELS = 10
TREND_WINDOW_YEARS = 5
LAND_COVER_YEAR = 2018
N_COLUMNS = 2
DOMINANT_LEVELS = [50, 60]     # only to describe how mixed the pixels are
DOMINANT_PATH = config.FIGURES_DIR / "land_cover" / "02_group_fractions" / f"thesis_dominant_class_corine_{LAND_COVER_YEAR}.png"
CURVES_PATH = config.FIGURES_DIR / "land_cover" / "03_trend_by_group" / f"thesis_trend_cci_corine_{TREND_WINDOW_YEARS}y_centred.png"
CCI_LC_CURVES_PATH = config.FIGURES_DIR / "land_cover" / "03_trend_by_group" / f"thesis_trend_cci_cci_lc_{TREND_WINDOW_YEARS}y_centred.png"

mask, lat, lon = read_iberia_mask()
with xr.open_dataset(CORINE_FRACTIONS_FILE) as ds:
    group_fraction = ds["group_fraction"].sel(year=LAND_COVER_YEAR).values
    group_names = []
    for name in ds["group"].values:
        group_names.append(str(name))
saved = []

# ---------------- 1. Dominant class and its fraction ----------------
dominant_index, dominant_fraction = dominant_group(group_fraction)
has_data = ~np.isnan(dominant_fraction)
n_pixels = int(has_data.sum())
print(f"CORINE {LAND_COVER_YEAR}: {n_pixels} pixels; median fraction of the dominant class "
      f"{100 * np.median(dominant_fraction[has_data]):.1f} %")
for level in DOMINANT_LEVELS:
    n_above = int(np.sum(dominant_fraction[has_data] >= level / 100))
    print(f"   dominant class >= {level} %: {n_above} pixels ({100 * n_above / n_pixels:.1f} %)")
title = f"CORINE Land Cover {LAND_COVER_YEAR}, level 2: dominant class of each 0.25° pixel"
saved.append(plots.plot_dominant_group(group_fraction, group_names, lat, lon, title, str(DOMINANT_PATH),
                                       only_present=True, show_title=False))

# ---------------- 2. Trend curves of CCI soil moisture by class ----------------
stl = load_stl_cube(stl_result_path("cci", TREND_WINDOW_YEARS))
if not (np.allclose(stl["lat"].values, lat) and np.allclose(stl["lon"].values, lon)):
    raise ValueError("the STL grid and the land cover grid do not match")
results = group_trend_curves(stl["trend"].values, group_fraction, group_names, MINIMUM_FRACTION, MINIMUM_PIXELS)
n_in_curves = 0
for result in results:
    if result["plotted"]:
        print(f"    {result['name']:52s} {result['n_pixels']:4d}  shown")
        n_in_curves = n_in_curves + result["n_pixels"]
print(f"    pixels in the curves: {n_in_curves}")

title = (f"CCI soil moisture: centred STL trend ({TREND_WINDOW_YEARS}-year window) of the pixels where a "
         f"CORINE level 2 class ({LAND_COVER_YEAR}) occupies >= {100 * MINIMUM_FRACTION:.0f} %")
saved.append(plots.plot_group_trend_curves(results, stl["time"].values, lat, lon, mask,
                                           "STL trend minus\npixel mean (m³ m⁻³)", title, str(CURVES_PATH),
                                           n_columns=N_COLUMNS, show_title=False, show_footnote=False))

# ---------------- 3. The same curves with the groups of CCI Land Cover ----------------
with xr.open_dataset(CCI_FRACTIONS_FILE) as ds:
    cci_lc_fraction = ds["group_fraction"].sel(year=LAND_COVER_YEAR).values
    cci_lc_names = []
    for name in ds["group"].values:
        cci_lc_names.append(str(name))
results = group_trend_curves(stl["trend"].values, cci_lc_fraction, cci_lc_names, MINIMUM_FRACTION, MINIMUM_PIXELS)
print("\nCCI Land Cover groups in the curves:")
for result in results:
    if result["plotted"]:
        print(f"    {result['name']:52s} {result['n_pixels']:4d}  shown")
title = (f"CCI soil moisture: centred STL trend ({TREND_WINDOW_YEARS}-year window) of the pixels where a "
         f"CCI Land Cover group ({LAND_COVER_YEAR}) occupies >= {100 * MINIMUM_FRACTION:.0f} %")
saved.append(plots.plot_group_trend_curves(results, stl["time"].values, lat, lon, mask,
                                           "STL trend minus\npixel mean (m³ m⁻³)", title, str(CCI_LC_CURVES_PATH),
                                           n_columns=N_COLUMNS, show_title=False, show_footnote=False))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
