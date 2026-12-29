"""
Figure of the soil texture part of the thesis (Results, Section 4.4): STL trend curves of CCI soil
moisture and E-OBS precipitation by silt tercile inside each Ward group, with the same inputs and
settings as plot_trend_by_texture.py (5-year window for the curves, Ward groups of CCI with k = 3 formed
with the 1-year trend as in the clustering section of the thesis (16-dec-2026), terciles inside each
group, centred curves, E-OBS precipitation with all pixels). Only the colours of the group map change:
those of the clustering figures of the thesis (THESIS_WARD_COLORS), so that each group has the same colour
in every figure.

Choice (decided on 16-dec-2026): only silt and CCI, because this figure shows both the general
result and the only exception (group 2 in 2022-2024); clay and sand give the same result.
Added on 17-dec-2026: two candidate figures with the three fractions (silt, clay and sand) of CCI,
one with soil moisture and precipitation and one with soil moisture only.

Outputs (figures\\soil\\trend_by_texture\\):
    thesis_trend_by_silt_tercile_cci_ward1y_5y.png               silt only, as before
    thesis_trend_by_texture_tercile_cci_ward1y_5y_with_rain.png  silt, clay and sand: soil moisture and rain
    thesis_trend_by_texture_tercile_cci_ward1y_5y.png            silt, clay and sand: soil moisture only
It prints the tercile edges and the pixels of each tercile.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\plot_thesis_figure.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.plots import THESIS_WARD_COLORS  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from soil.plots import plot_trend_by_all_texture_terciles, plot_trend_by_texture_tercile  # noqa: E402
from soil.texture import tercile_labels  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCT = "cci"
FRACTION = "silt"
ALL_FRACTIONS = ["silt", "clay", "sand"]
TREND_WINDOW_YEARS = 5
# Ward groups are formed with the 1-year trend, as in the clustering section of the thesis (16-dec-2026)
WARD_WINDOW_YEARS = 1
N_CLUSTERS = 3
DAYS_PER_YEAR = 365.25
TEXTURE_PATH = config.SOIL_PROCESSED_DIR / "soilgrids_texture_0-5cm_025deg.nc"
OUT_DIR = config.FIGURES_DIR / "soil" / "trend_by_texture"
OUT_PATH = OUT_DIR / f"thesis_trend_by_{FRACTION}_tercile_{PRODUCT}_ward{WARD_WINDOW_YEARS}y_{TREND_WINDOW_YEARS}y.png"
ALL_OUT_NAME = f"thesis_trend_by_texture_tercile_{PRODUCT}_ward{WARD_WINDOW_YEARS}y_{TREND_WINDOW_YEARS}y"

# ---------------- 1. Ward groups of the soil moisture trend ----------------
ward_trend = load_stl_cube(stl_result_path(PRODUCT, WARD_WINDOW_YEARS))["trend"]
ward_curves, valid = pixel_curves(ward_trend)
ward_curves = centred_curves(ward_curves)
labels = relabel_by_size(cut_tree(ward_linkage(ward_curves), N_CLUSTERS))

# Curves to draw: the trend of TREND_WINDOW_YEARS on the same pixels
soil_trend = load_stl_cube(stl_result_path(PRODUCT, TREND_WINDOW_YEARS))["trend"]
soil_curves, valid_curves = pixel_curves(soil_trend)
if not np.array_equal(valid, valid_curves):
    raise ValueError(f"{PRODUCT}: the 1-year and {TREND_WINDOW_YEARS}-year trends have different valid pixels")
soil_curves = centred_curves(soil_curves)
cluster_map = values_to_map(labels, valid)
print(f"{PRODUCT}: group sizes {np.bincount(labels).tolist()}")

# ---------------- 2. Precipitation curves on the same pixels ----------------
rain_path = config.CLIMATE_STL_RESULTS / f"eobs_rr_monthly_stl_{TREND_WINDOW_YEARS}y.nc"
rain_values = load_stl_cube(str(rain_path))["trend"].transpose("time", "lat", "lon").values.astype("float64")
rain_curves = rain_values[:, valid].T
with_rain = np.isfinite(rain_curves).all(axis=1)
rain_curves[with_rain] = centred_curves(rain_curves[with_rain]) * DAYS_PER_YEAR

# ---------------- 3. Terciles of the fraction inside each group ----------------
texture = xr.open_dataset(TEXTURE_PATH)
fraction_values = texture[f"{FRACTION}_mean"].values[valid]
if not np.isfinite(fraction_values).all():
    raise ValueError(f"{FRACTION}: some clustered pixels have no SoilGrids data")
terciles, edges = tercile_labels(fraction_values, labels)
for cluster in edges:
    print(f"   group {cluster + 1}: tercile edges {edges[cluster][0]:.1f} and {edges[cluster][1]:.1f} %; "
          f"pixels per tercile {np.bincount(terciles[labels == cluster], minlength=3).tolist()}")

# ---------------- 4. Figure ----------------
product_label = PRODUCTS[PRODUCT]["label"]
columns = [
    {"title": f"{product_label} soil moisture", "units": "m³ m⁻³", "curves": soil_curves,
     "use": np.ones(len(labels), dtype=bool)},
    {"title": "E-OBS precipitation", "units": "mm per year", "curves": rain_curves, "use": with_rain},
]
title = (f"STL trend ({TREND_WINDOW_YEARS} years, 2010-2024), centred, by {FRACTION} tercile inside "
         f"each Ward group of the {product_label} soil moisture trend ({WARD_WINDOW_YEARS}-year window)")
print("saved:", plot_trend_by_texture_tercile(
    soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values,
    cluster_map, values_to_map(terciles, valid), values_to_map(fraction_values, valid),
    labels, terciles, fraction_values, FRACTION, columns, title, str(OUT_PATH),
    cluster_colors=THESIS_WARD_COLORS[(PRODUCT, WARD_WINDOW_YEARS)], show_title=False))

# ---------------- 5. Figures with the three fractions ----------------
textures = []
for fraction in ALL_FRACTIONS:
    values = texture[f"{fraction}_mean"].values[valid]
    if not np.isfinite(values).all():
        raise ValueError(f"{fraction}: some clustered pixels have no SoilGrids data")
    fraction_terciles, fraction_edges = tercile_labels(values, labels)
    print(f"{fraction}:")
    for cluster in fraction_edges:
        print(f"   group {cluster + 1}: tercile edges {fraction_edges[cluster][0]:.1f} and "
              f"{fraction_edges[cluster][1]:.1f} %")
    textures.append({"name": fraction, "terciles": fraction_terciles,
                     "tercile_map": values_to_map(fraction_terciles, valid), "fraction_values": values})

soil_variable = {"short_title": "soil moisture", "units": "m³ m⁻³", "curves": soil_curves,
                 "use": np.ones(len(labels), dtype=bool)}
rain_variable = {"short_title": "precipitation", "units": "mm per year", "curves": rain_curves, "use": with_rain}
all_title = (f"STL trend ({TREND_WINDOW_YEARS} years, 2010-2024), centred, of {product_label} soil moisture "
             f"by texture tercile inside each Ward group ({WARD_WINDOW_YEARS}-year window)")
print("saved:", plot_trend_by_all_texture_terciles(
    soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values, cluster_map, labels,
    textures, [soil_variable, rain_variable], all_title, str(OUT_DIR / f"{ALL_OUT_NAME}_with_rain.png"),
    cluster_colors=THESIS_WARD_COLORS[(PRODUCT, WARD_WINDOW_YEARS)], show_title=False))
print("saved:", plot_trend_by_all_texture_terciles(
    soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values, cluster_map, labels,
    textures, [soil_variable], all_title, str(OUT_DIR / f"{ALL_OUT_NAME}.png"),
    cluster_colors=THESIS_WARD_COLORS[(PRODUCT, WARD_WINDOW_YEARS)], show_title=False))
