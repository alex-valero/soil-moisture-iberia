"""
STL trend curves by land cover group: for each group, the pixels where the group occupies at least
MINIMUM_FRACTION of the pixel, with their STL trend curves, the median and the 25-75 % band, and a map
of which pixels were selected.

Combinations: soil moisture ERA5-Land and CCI x land cover groups of CORINE (level 2) and of CCI LC
(9 groups), land cover of LAND_COVER_YEAR, STL trend window TREND_WINDOW_YEARS. The curves are
centred (each pixel minus its own mean), to compare the shape of the change and not the level (the
figures with the curves as they are were dropped on 29-oct-2026).

Descriptive only (no test). The pixels of a group are often concentrated in a few regions, so the
curve of a group mixes land cover and regional climate. The STL trend is less reliable at the edges
(2010 and 2024).

Input:  Data\\SM\\processed\\stl_results\\{era5,cci}_monthly_stl_<N>y.nc
        Data\\SM\\processed\\land_cover\\{cci_lc_fractions_2010_2022, corine_fractions_2012_2018}.nc
Output: figures\\land_cover\\03_trend_by_group\\trend_<sm>_<land cover>_<N>y_centred.png
It prints, for each combination, the number of pixels of each group and whether it is shown.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\plot_trend_by_land_cover.py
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
from land_cover.fractions import CCI_FRACTIONS_FILE, CORINE_FRACTIONS_FILE  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
MINIMUM_FRACTION = 0.5    # a pixel enters a group if the group occupies at least 50 % of it
MINIMUM_PIXELS = 10         # groups with fewer selected pixels are not drawn
TREND_WINDOW_YEARS = 5
LAND_COVER_YEAR = 2018
SOIL_MOISTURE_PRODUCTS = ["era5", "cci"]
LAND_COVER_PRODUCTS = [
    ("corine", "CORINE level 2", CORINE_FRACTIONS_FILE),
    ("cci_lc", "CCI LC groups", CCI_FRACTIONS_FILE),
]
OUT_DIR = config.FIGURES_DIR / "land_cover" / "03_trend_by_group"

mask, lat, lon = read_iberia_mask()
saved = []

for sm_product in SOIL_MOISTURE_PRODUCTS:
    stl = load_stl_cube(stl_result_path(sm_product, TREND_WINDOW_YEARS))
    trend = stl["trend"].values
    time = stl["time"].values
    if not (np.allclose(stl["lat"].values, lat) and np.allclose(stl["lon"].values, lon)):
        raise ValueError("the STL grid and the land cover grid do not match")

    for lc_short, lc_label, lc_path in LAND_COVER_PRODUCTS:
        with xr.open_dataset(lc_path) as ds:
            group_fraction = ds["group_fraction"].sel(year=LAND_COVER_YEAR).values
            group_names = []
            for name in ds["group"].values:
                group_names.append(str(name))

        sm_label = PRODUCTS[sm_product]["label"]
        print(f"\n{sm_label} x {lc_label} {LAND_COVER_YEAR} (pixels with >= {100 * MINIMUM_FRACTION:.0f} % of the group)")

        results = group_trend_curves(trend, group_fraction, group_names, MINIMUM_FRACTION, MINIMUM_PIXELS)
        for result in results:
            if result["plotted"]:
                shown = "shown"
            else:
                shown = "not shown"
            print(f"    {result['name']:52s} {result['n_pixels']:4d}  {shown}")

        y_label = "STL trend minus\npixel mean (m³ m⁻³)"
        title = (f"{sm_label}: STL trend ({TREND_WINDOW_YEARS}-year window) of the pixels where a "
                 f"{lc_label} {LAND_COVER_YEAR} group occupies >= {100 * MINIMUM_FRACTION:.0f} %, "
                 f"centred curves (each pixel minus its mean)")
        path = OUT_DIR / f"trend_{sm_product}_{lc_short}_{TREND_WINDOW_YEARS}y_centred.png"
        saved.append(plots.plot_group_trend_curves(results, time, lat, lon, mask, y_label, title, str(path)))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
