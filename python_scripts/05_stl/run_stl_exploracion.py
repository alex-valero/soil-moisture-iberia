"""
STL, phase 1 (exploratory): a few reference pixels, several trend windows, ERA5-Land and CCI GAPFILLED.

It does not choose any window: it is meant to UNDERSTAND what each window does.

Output (in figures\\stl\\01_exploracion\\):
    stl_<product>_<region>_<ilat>_<ilon>.png   decomposition of each pixel (trend / residual / cycle)
    tendencia_vs_gapmask.png                   ERA5 vs CCI trend and fraction of observed CCI data
    diagnosticos.csv                           diagnostics table per product, pixel and window
It also prints the diagnostics table.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\run_stl_exploracion.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools import plots  # noqa: E402
from stl_tools.data import PRODUCTS, load_cube, load_gapmask, load_mask  # noqa: E402
from stl_tools.decompose import describe_settings, stl_series, trend_window_from_years, window_name  # noqa: E402
from stl_tools.diagnostics import summarize  # noqa: E402
from stl_tools.pixels import describe_pixel, file_safe_name, select_pixels  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
MAIN_WINDOW_YEARS = 5          # window used for the grey curve and the trend-vs-gapmask figure
# Reference point of each region (the closest pixel of the mask is used). Declared a priori.
REGIONS = {
    "North (northern plateau)": (42.0, -4.5),
    "Centre (La Mancha)": (39.5, -3.5),
    "South (Guadalquivir)": (37.7, -4.5),
}
LOW_YEARS = (2015, 2019)       # years where we look for the pixel that loses most CCI observations...
REF_YEARS = (2020, 2024)       # ...compared with these years
OUT_DIR = config.FIGURES_DIR / "stl" / "01_exploracion"
THESIS_FIGURES = ["stl_cci_south_25_19.png"]   # figures used in the thesis (drawn without title)
MAKE_PLOTS = True

# ---------------- steps ----------------
main_window = window_name(MAIN_WINDOW_YEARS)
mask = load_mask()
gapmask = load_gapmask(mask)
pixels = select_pixels(mask, REGIONS, gapmask, LOW_YEARS, REF_YEARS)

table_rows = []
main_trends = {}          # {product: {pixel name: trend of the main window}}, for the last figure
for product in PRODUCTS_TO_RUN:
    cube = load_cube(product, mask)
    main_trends[product] = {}
    for pixel in pixels:
        series = cube.isel(lat=pixel["ilat"], lon=pixel["ilon"])
        time = series["time"].values
        months = series["time"].dt.month.values
        y = series.values.astype("float64")

        # STL with each window, and its diagnostics
        components = {}
        for years in TREND_WINDOWS_YEARS:
            trend_window = trend_window_from_years(years)
            trend, seasonal, resid = stl_series(y, trend_window)
            components[window_name(years)] = {"trend": trend, "seasonal": seasonal, "resid": resid}

            row = {"producto": product, "pixel": pixel["name"], "lat": pixel["lat"], "lon": pixel["lon"],
                   "ventana": window_name(years), "trend_meses": trend_window}
            row.update(summarize(y, trend, seasonal, resid, months))
            table_rows.append(row)

        main_trends[product][pixel["name"]] = xr.DataArray(components[main_window]["trend"],
                                                           coords={"time": time}, dims="time")
        if MAKE_PLOTS:
            file_name = f"stl_{product}_{file_safe_name(pixel['name'])}_{pixel['ilat']}_{pixel['ilon']}.png"
            title = f"{PRODUCTS[product]['label']} · {describe_pixel(pixel)}"
            subtitle = describe_settings(trend_window_from_years(MAIN_WINDOW_YEARS))
            # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
            show_title = file_name not in THESIS_FIGURES
            plots.plot_decomposition(time, y, components, main_window, title, subtitle,
                                     os.path.join(OUT_DIR, file_name), show_title=show_title)

# Diagnostics table (CSV column names are kept in Spanish so existing files stay consistent)
table = pd.DataFrame(table_rows)
os.makedirs(OUT_DIR, exist_ok=True)
table.to_csv(os.path.join(OUT_DIR, "diagnosticos.csv"), index=False)

# Trend of the main window of both products next to the fraction of observed CCI data
if MAKE_PLOTS and "era5" in PRODUCTS_TO_RUN and "cci" in PRODUCTS_TO_RUN:
    observed_fraction = {}
    for pixel in pixels:
        observed_fraction[pixel["name"]] = gapmask.isel(lat=pixel["ilat"], lon=pixel["ilon"])
    plots.plot_trend_vs_gapmask(main_trends, observed_fraction, main_window,
                                os.path.join(OUT_DIR, "tendencia_vs_gapmask.png"))

pd.set_option("display.width", 200, "display.max_columns", 30)
columns_to_print = ["producto", "pixel", "ventana", "trend_meses", "var_trend", "var_seasonal", "var_resid",
                    "acf1", "acf12", "leak", "trend_range", "add_err"]
print(table[columns_to_print].round(3).to_string(index=False))
