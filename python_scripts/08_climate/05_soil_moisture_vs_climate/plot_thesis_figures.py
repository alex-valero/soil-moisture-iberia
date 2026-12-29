"""
Figures of the precipitation and temperature part of the thesis (Results, Section 4.4), with the same
inputs and settings as the working scripts of this folder (only the layout changes):
  1. Direction of the slopes (as plot_slope_sign_agreement.py): soil moisture vs E-OBS precipitation,
     Theil-Sen slope of the STL trend (5 years), STL recomputed without 2010 (2011-2024), sign only.
     One row: ERA5-Land and CCI. Black dots: the 56 pixels far from every rain gauge.
  1b. The same slopes as a scatter plot (as compare_slope_maps.py, only 2011-2024), and, only as a check,
     the share of pixels with the same sign once the smallest slopes (below the 20th percentile of either
     variable, as the "flat20" version of plot_slope_sign_agreement.py) are removed, with its map.
  2. Trend curves by Ward group (as plot_trend_by_soil_moisture_cluster.py): Ward groups of the 1-year
     trend (the clustering of the thesis, 16-dec-2026), curves of the 5-year trend, one figure
     per product, three columns: soil moisture, E-OBS precipitation (all pixels) and maximum
     temperature (tx). Group colours as in the clustering figures of the thesis (THESIS_WARD_COLORS).
  3. The same curves with the STL computed again on 2011-2024 (without 2010), same Ward groups
     (1-year trend, 2010-2024); in the thesis next to those of step 2 (16-dec-2026).

Choices (decided on 14-dec-2026): the version without 2010 for the sign map, because 2010 is a
very wet year at the edge of the series; rain with all pixels in the curves (the version without the
flagged pixels is in the working figures); tx and not tg, because tx is the temperature compared in
the slope maps.

Output:
    figures\\climate\\thesis\\thesis_slope_sign_rain_5y_2011-2024.png
    figures\\climate\\thesis\\thesis_slope_scatter_rain_5y_2011-2024.png
    figures\\climate\\thesis\\thesis_slope_sign_rain_5y_2011-2024_flat20.png
    figures\\climate\\thesis\\thesis_trend_by_<product>_ward_5y.png
    figures\\climate\\thesis\\thesis_trend_by_<product>_ward_5y_2011-2024.png  (step 3, STL without 2010)
It prints the percentage of pixels in each class and the group sizes.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_thesis_figures.py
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
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.plots import THESIS_WARD_COLORS  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS, apply_mask, load_cube, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
TREND_WINDOW_YEARS = 5
# Ward groups are formed with the 1-year trend, as in the clustering section of the thesis (16-dec-2026);
# the curves drawn for each group are those of TREND_WINDOW_YEARS
WARD_WINDOW_YEARS = 1
ESTIMATOR = "theilsen"
SIGN_VERSION = "2011-2024_stl"      # STL recomputed without 2010
N_CLUSTERS = 3
FLAT_PERCENTILE = 20      # only for the check of step 1b
NEAR_ZERO_RAIN = 20.0     # mm per year per decade; only to describe the scatter plot
DAYS_PER_YEAR = 365.25
SOIL_MOISTURE_PRODUCTS = ["era5", "cci"]
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "thesis"

mask = load_mask()
lat = mask["lat"].values
lon = mask["lon"].values
flagged_map = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1
saved = []

# ---------------- 1. Direction of the slopes: soil moisture vs precipitation ----------------
trend_window = trend_window_from_years(TREND_WINDOW_YEARS)
slopes = {}
for product in SOIL_MOISTURE_PRODUCTS:
    saved_trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    slopes[product] = slopes_for_both_periods(load_cube(product, mask), saved_trend, trend_window, ESTIMATOR)
with xr.open_dataset(config.CLIMATE_PROCESSED / "eobs_rr_monthly_2010_2024.nc") as ds:
    rain_cube = apply_mask(ds["rr"].astype("float64").load(), mask)
saved_trend = load_stl_cube(str(config.CLIMATE_STL_RESULTS / f"eobs_rr_monthly_stl_{TREND_WINDOW_YEARS}y.nc"))["trend"]
slopes["rr"] = slopes_for_both_periods(rain_cube, saved_trend, trend_window, ESTIMATOR)

# Same pixels as the working figure: valid in every variable and in both versions
pixels = mask.values.copy()
for name in slopes:
    for version in slopes[name]:
        pixels = pixels & np.isfinite(slopes[name][version])
print(f"pixels: {int(pixels.sum())}")

class_text = {
    BOTH_DOWN: "SM down, rain down",
    BOTH_UP: "SM up, rain up",
    SOIL_UP_CLIMATE_DOWN: "SM up, rain down",
    SOIL_DOWN_CLIMATE_UP: "SM down, rain up",
    FLAT: "flat (either)",
}
maps = {"": {}}
class_labels = {}
class_text_flat = dict(class_text)
class_text_flat[FLAT] = "small slope (either)"
for product in SOIL_MOISTURE_PRODUCTS:
    column = f"{PRODUCTS[product]['label']} soil moisture vs E-OBS precipitation"
    classes = sign_agreement_classes(slopes[product][SIGN_VERSION], slopes["rr"][SIGN_VERSION], pixels, 0.0, 0.0)
    maps[""][column] = classes
    class_labels[column] = class_text
    line = f"  {PRODUCTS[product]['label']:10s}"
    for k in [BOTH_DOWN, BOTH_UP, SOIL_UP_CLIMATE_DOWN, SOIL_DOWN_CLIMATE_UP]:
        share = 100.0 * int((classes == k).sum()) / int(pixels.sum())
        line = line + f" | {class_text[k]} {share:.1f} %"
    print(line)

title = (f"Direction of the Theil-Sen slopes of the STL trend ({TREND_WINDOW_YEARS} years), "
         f"2011-2024 (STL recomputed without 2010), sign only")
saved.append(plots_soil_moisture_vs_climate.plot_sign_agreement_maps(
    lat, lon, maps, class_labels, title,
    str(OUT_DIR / f"thesis_slope_sign_rain_{TREND_WINDOW_YEARS}y_2011-2024.png"),
    flagged=flagged_map, flagged_columns=list(maps[""]),
    flagged_label="pixels >= 60 km from every rain gauge in some year 2011-2024", show_title=False))

# ---------------- 1b. Same slopes as a scatter plot, and the check with the smallest slopes removed ----------------
# The flat rule of plot_slope_sign_agreement.py (|slope| of either variable below the 20th percentile of that
# variable) is used here only as a check: how many pixels agree in sign once the smallest slopes are removed.
panels = [[]]
flat_maps = {"": {}}
flat_class_labels = {}
for product in SOIL_MOISTURE_PRODUCTS:
    soil = slopes[product][SIGN_VERSION]
    rain = slopes["rr"][SIGN_VERSION] * DAYS_PER_YEAR      # mm/day -> mm per year (per decade)
    panels[0].append({"title": f"{PRODUCTS[product]['label']}, 2011-2024", "x": rain[pixels], "y": soil[pixels],
                      "flagged": flagged_map[pixels]})
    limits = [flat_limit(soil, pixels, FLAT_PERCENTILE), flat_limit(slopes["rr"][SIGN_VERSION], pixels, FLAT_PERCENTILE)]
    classes = sign_agreement_classes(soil, slopes["rr"][SIGN_VERSION], pixels, limits[0], limits[1])
    column = f"{PRODUCTS[product]['label']} soil moisture vs E-OBS precipitation"
    flat_maps[""][column] = classes
    flat_class_labels[column] = class_text_flat
    n_kept = int(((classes > 0) & (classes != FLAT)).sum())
    n_same = int(((classes == BOTH_DOWN) | (classes == BOTH_UP)).sum())
    print(f"  {PRODUCTS[product]['label']}: flat (P{FLAT_PERCENTILE:g}) {100 * int((classes == FLAT).sum()) / int(pixels.sum()):.1f} %; "
          f"same direction among the rest {n_same}/{n_kept} = {100 * n_same / n_kept:.1f} %; "
          f"SM down and rain up among the rest {100 * int((classes == SOIL_DOWN_CLIMATE_UP).sum()) / n_kept:.1f} %")
    near_zero_rain = pixels & (np.abs(rain) < NEAR_ZERO_RAIN)
    print(f"     pixels with |rain slope| < {NEAR_ZERO_RAIN:g} mm/year per decade: {int(near_zero_rain.sum())}, "
          f"median soil moisture slope {np.median(soil[near_zero_rain]):+.4f} m3/m3 per decade, "
          f"{100 * np.mean(soil[near_zero_rain] < 0):.0f} % negative")
saved.append(plots_soil_moisture_vs_climate.plot_sign_agreement_maps(
    lat, lon, flat_maps, flat_class_labels,
    f"Direction of the Theil-Sen slopes of the STL trend ({TREND_WINDOW_YEARS} years), 2011-2024 (STL recomputed "
    f"without 2010); grey: |slope| of either variable below its {FLAT_PERCENTILE:g}th percentile",
    str(OUT_DIR / f"thesis_slope_sign_rain_{TREND_WINDOW_YEARS}y_2011-2024_flat{FLAT_PERCENTILE:g}.png"),
    flagged=flagged_map, flagged_columns=list(flat_maps[""]),
    flagged_label="pixels >= 60 km from every rain gauge in some year 2011-2024", show_title=False))
saved.append(plots_soil_moisture_vs_climate.plot_slope_scatter(
    panels, "E-OBS precipitation slope (mm per year per decade)", "soil moisture slope (m³ m⁻³ per decade)",
    f"Theil-Sen slope of the STL trend ({TREND_WINDOW_YEARS} years), 2011-2024 (STL recomputed without 2010), pixel by pixel",
    str(OUT_DIR / f"thesis_slope_scatter_rain_{TREND_WINDOW_YEARS}y_2011-2024.png"), legend_location="lower right", show_title=False))

# ---------------- 2. Trend curves by Ward group ----------------
eobs_trends = {}
for var in ["rr", "tx"]:
    path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{TREND_WINDOW_YEARS}y.nc"
    eobs_trends[var] = load_stl_cube(str(path))["trend"]

groups_of_product = {}
for product in SOIL_MOISTURE_PRODUCTS:
    # Ward groups from the 1-year trend
    ward_trend = load_stl_cube(stl_result_path(product, WARD_WINDOW_YEARS))["trend"]
    ward_curves, valid = pixel_curves(ward_trend)
    ward_curves = centred_curves(ward_curves)
    labels = relabel_by_size(cut_tree(ward_linkage(ward_curves), N_CLUSTERS))

    # Curves to draw: the trend of TREND_WINDOW_YEARS on the same pixels (same mask, same order)
    soil_trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    soil_curves, valid_curves = pixel_curves(soil_trend)
    if not np.array_equal(valid, valid_curves):
        raise ValueError(f"{product}: the 1-year and {TREND_WINDOW_YEARS}-year trends have different valid pixels")
    soil_curves = centred_curves(soil_curves)
    cluster_map = values_to_map(labels, valid)
    print(f"{product}: group sizes {np.bincount(labels).tolist()}")
    groups_of_product[product] = {"labels": labels, "valid": valid, "cluster_map": cluster_map}

    # E-OBS curves on the same pixels and in the same order as the soil moisture curves
    eobs_curves = {}
    for var in ["rr", "tx"]:
        values = eobs_trends[var].transpose("time", "lat", "lon").values.astype("float64")
        eobs_curves[var] = values[:, valid].T
    with_eobs_data = np.isfinite(eobs_curves["rr"]).all(axis=1)
    for var in ["rr", "tx"]:
        eobs_curves[var][with_eobs_data] = centred_curves(eobs_curves[var][with_eobs_data])

    product_label = PRODUCTS[product]["label"]
    columns = [
        {"title": f"{product_label} soil moisture", "units": "m³ m⁻³", "curves": soil_curves,
         "use": np.ones(len(labels), dtype=bool)},
        {"title": "E-OBS precipitation", "units": "mm per year", "curves": eobs_curves["rr"] * DAYS_PER_YEAR,
         "use": with_eobs_data},
        {"title": "E-OBS maximum temperature", "units": "°C", "curves": eobs_curves["tx"],
         "use": with_eobs_data},
    ]
    title = (f"Centred STL trend ({TREND_WINDOW_YEARS} years, 2010-2024) by Ward group of the "
             f"{product_label} soil moisture trend ({WARD_WINDOW_YEARS}-year window, {N_CLUSTERS} groups)")
    path = OUT_DIR / f"thesis_trend_by_{product}_ward{WARD_WINDOW_YEARS}y_{TREND_WINDOW_YEARS}y.png"
    saved.append(plots_soil_moisture_vs_climate.plot_trend_curves_by_cluster(
        soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values, cluster_map, labels,
        columns, title, str(path), colors=THESIS_WARD_COLORS[(product, WARD_WINDOW_YEARS)], show_title=False))

# ---------------- 3. The same curves without 2010 ----------------
# STL computed again on 2011-2024 for soil moisture, precipitation and tx (in memory only, checked with
# verify_stl_cube, as in the slope maps without 2010). The Ward groups are those of step 2 (2010-2024),
# so that the pixels and colours are the same as in the clustering section.
trends_2011 = {}
for var in ["rr", "tx"]:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        cube = apply_mask(ds[var].astype("float64").load(), mask)
    cube_2011 = cube.sel(time=slice("2011-01-01", None))
    decomposition = stl_cube(cube_2011, trend_window)
    verify_stl_cube(decomposition, cube_2011)
    trends_2011[var] = decomposition["trend"]

for product in SOIL_MOISTURE_PRODUCTS:
    cube_2011 = load_cube(product, mask).sel(time=slice("2011-01-01", None))
    decomposition = stl_cube(cube_2011, trend_window)
    verify_stl_cube(decomposition, cube_2011)
    soil_trend = decomposition["trend"]
    labels = groups_of_product[product]["labels"]
    valid = groups_of_product[product]["valid"]

    # Curves on the pixels of the groups, in the same order as the labels
    curves = {}
    for name, trend in [("soil", soil_trend), ("rr", trends_2011["rr"]), ("tx", trends_2011["tx"])]:
        curves[name] = trend.transpose("time", "lat", "lon").values.astype("float64")[:, valid].T
    if not np.isfinite(curves["soil"]).all():
        raise ValueError(f"{product}: some grouped pixels have no soil moisture trend in 2011-2024")
    curves["soil"] = centred_curves(curves["soil"])
    with_eobs_data = np.isfinite(curves["rr"]).all(axis=1)
    for name in ["rr", "tx"]:
        curves[name][with_eobs_data] = centred_curves(curves[name][with_eobs_data])

    product_label = PRODUCTS[product]["label"]
    columns = [
        {"title": f"{product_label} soil moisture", "units": "m³ m⁻³", "curves": curves["soil"],
         "use": np.ones(len(labels), dtype=bool)},
        {"title": "E-OBS precipitation", "units": "mm per year", "curves": curves["rr"] * DAYS_PER_YEAR,
         "use": with_eobs_data},
        {"title": "E-OBS maximum temperature", "units": "°C", "curves": curves["tx"],
         "use": with_eobs_data},
    ]
    title = (f"Centred STL trend ({TREND_WINDOW_YEARS} years, 2011-2024, STL recomputed without 2010) by Ward group "
             f"of the {product_label} soil moisture trend ({WARD_WINDOW_YEARS}-year window, 2010-2024, {N_CLUSTERS} groups)")
    path = OUT_DIR / f"thesis_trend_by_{product}_ward{WARD_WINDOW_YEARS}y_{TREND_WINDOW_YEARS}y_2011-2024.png"
    saved.append(plots_soil_moisture_vs_climate.plot_trend_curves_by_cluster(
        soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values,
        groups_of_product[product]["cluster_map"], labels, columns, title, str(path),
        colors=THESIS_WARD_COLORS[(product, WARD_WINDOW_YEARS)], show_title=False))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
