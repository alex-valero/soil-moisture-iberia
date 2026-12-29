"""
Regional mean of the STL trend (5 years) of soil moisture (ERA5-Land, ESA CCI GAPFILLED) and of the
E-OBS precipitation, mean temperature and maximum temperature, in three regions: south, Mediterranean
(Catalonia, Valencian Community, Balearic Islands) and north (definitions in climate/regions.py).
It shows whether soil moisture keeps going down where precipitation no longer does.

Choices (decided on 10-nov-2026):
  - Trend window 5 years (61 months).
  - Two versions: the saved STL trend (2010-2024) and the STL recomputed without 2010 (2011-2024, in
    memory).
  - Curves CENTRED: regional mean minus its own mean over the period shown, so only the shape matters.
  - Regional mean = simple mean of the pixels. Same pixels for every variable: those of the mask with
    E-OBS data (981).
  - Precipitation in mm per year (mean daily rate x 365.25), with and without the 56 pixels flagged as
    far from every rain gauge (only the south and the Atlantic side have flagged pixels).

Output:
    figures\\climate\\regional_trends\\regions_map.png
    figures\\climate\\regional_trends\\regional_trend_curves_5y_2010-2024.png
    figures\\climate\\regional_trends\\regional_trend_curves_5y_2011-2024_stl.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_regional_trend_curves.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402
from stl_tools.data import apply_mask, load_cube, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.plots import PRODUCT_COLORS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
TREND_WINDOW_YEARS = 5
VERSIONS = ["2010-2024", "2011-2024_stl"]
VERSION_LABEL = {"2010-2024": "2010-2024", "2011-2024_stl": "2011-2024 (STL recomputed without 2010)"}
REGION_NAMES = ["south", "mediterranean", "north"]
DAYS_PER_YEAR = 365.25
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "regional_trends"
RAIN_COLOR = "#1baf7a"
TG_COLOR = "#eda100"
TX_COLOR = "#e34948"


def trends_for_both_versions(cube, saved_trend, trend_window):
    """Saved STL trend (2010-2024) and STL trend recomputed without 2010, as numpy arrays (time, lat, lon)."""
    cube_2011 = cube.sel(time=slice("2011-01-01", None))
    decomposition = stl_cube(cube_2011, trend_window)
    verify_stl_cube(decomposition, cube_2011)
    return {"2010-2024": saved_trend.values, "2011-2024_stl": decomposition["trend"].values}


def centred_regional_curves(trend, regions):
    """For each region: simple mean over its pixels at each time, minus the mean of that curve."""
    curves = {}
    for name in regions:
        curve = trend[:, regions[name]].mean(axis=1)
        curves[name] = curve - curve.mean()
    return curves


# ---------------- 1. Regions ----------------
mask = load_mask()
lat = mask["lat"].values
lon = mask["lon"].values
trend_window = trend_window_from_years(TREND_WINDOW_YEARS)

eobs_monthly = {}
for var in ["rr", "tg", "tx"]:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        eobs_monthly[var] = apply_mask(ds[var].astype("float64").load(), mask)
with_eobs_data = np.isfinite(eobs_monthly["rr"].values).all(axis=0)
pixels = mask.values & with_eobs_data

unit_names = nearest_unit_names(lat, lon, pixels, read_admin_units(MASK_COUNTRIES))
regions = region_masks(lat, lon, pixels, unit_names)
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1
regions_without_flagged = {}
for name in REGION_NAMES:
    regions_without_flagged[name] = regions[name] & ~flagged
    print(f"{name}: {int(regions[name].sum())} pixels ({int((regions[name] & flagged).sum())} flagged)")
print("saved:", plots_soil_moisture_vs_climate.plot_region_map(lat, lon, regions, "Regions of the regional trend curves",
                                      str(OUT_DIR / "regions_map.png")))

# ---------------- 2. STL trends, both versions ----------------
trends = {}   # trends[name][version] -> array (time, lat, lon)
for product in ["era5", "cci"]:
    saved = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    trends[product] = trends_for_both_versions(load_cube(product, mask), saved, trend_window)
for var in ["rr", "tg", "tx"]:
    path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{TREND_WINDOW_YEARS}y.nc"
    saved = load_stl_cube(str(path))["trend"]
    trends[var] = trends_for_both_versions(eobs_monthly[var], saved, trend_window)

# ---------------- 3. Figures ----------------
full_time = eobs_monthly["rr"]["time"].values
for version in VERSIONS:
    if version == "2010-2024":
        time = full_time
    else:
        time = full_time[12:]
    rows = [
        {"units": "soil moisture (m³ m⁻³)",
         "lines": [{"label": "ERA5-Land", "color": PRODUCT_COLORS["era5"], "style": "-",
                    "curves": centred_regional_curves(trends["era5"][version], regions)},
                   {"label": "ESA CCI SM", "color": PRODUCT_COLORS["cci"], "style": "-",
                    "curves": centred_regional_curves(trends["cci"][version], regions)}]},
        {"units": "precipitation (mm per year)",
         "lines": [{"label": "E-OBS, all pixels", "color": RAIN_COLOR, "style": "-",
                    "curves": centred_regional_curves(trends["rr"][version] * DAYS_PER_YEAR, regions)},
                   {"label": "E-OBS, without flagged", "color": RAIN_COLOR, "style": "--",
                    "curves": centred_regional_curves(trends["rr"][version] * DAYS_PER_YEAR,
                                                      regions_without_flagged)}]},
        {"units": "temperature (°C)",
         "lines": [{"label": "E-OBS mean (tg)", "color": TG_COLOR, "style": "-",
                    "curves": centred_regional_curves(trends["tg"][version], regions)},
                   {"label": "E-OBS maximum (tx)", "color": TX_COLOR, "style": "-",
                    "curves": centred_regional_curves(trends["tx"][version], regions)}]},
    ]
    title = (f"Regional mean of the STL trend ({TREND_WINDOW_YEARS} years), centred, {VERSION_LABEL[version]}")
    print("saved:", plots_soil_moisture_vs_climate.plot_regional_trend_curves(
        time, rows, REGION_NAMES, title,
        str(OUT_DIR / f"regional_trend_curves_{TREND_WINDOW_YEARS}y_{version}.png")))
