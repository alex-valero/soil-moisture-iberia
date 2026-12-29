"""
STL trend curves of soil moisture and precipitation by soil texture tercile, inside each Ward cluster
of the soil moisture trend (hypothesis H4, exploratory step).

It shows whether, inside a group of pixels with the same trend shape (and roughly the same climate),
the pixels with more clay, sand or silt behave differently, with similar precipitation. There is no
recovery measure: it is a first look (decided on 13-nov-2026).

Choices (decided on 13-nov-2026):
  - Texture: SoilGrids 2.0, 0-5 cm, mean fraction per 0.25 deg pixel (aggregate_soilgrids.py).
  - The three fractions (clay, sand, silt), one figure each: they point to different mechanisms
    (cracks: clay; water repellency: sand; crust: silt). They add up to 100 %, so they are not
    independent.
  - Terciles computed inside each Ward cluster (each cluster split in three parts of the same size).
  - The three Ward clusters of each product (not only those that show the behaviour) and both
    products: CCI (where a crust could be seen) and ERA5-Land (a model without crusts, as a control).
  - Ward clusters as in 06_clustering/plot_ward_clusters.py (STL trend, 5 years, centred curves,
    Euclidean distance, 3 clusters numbered by size), done again here (the labels are not saved).
  - Curves CENTRED (each pixel minus its own mean), STL of 2010-2024 (the saved one). Mean of each
    tercile = simple mean of its pixels.
  - Precipitation: E-OBS for both products (the only precipitation with STL computed), in mm per year
    (mean daily rate x 365.25), all pixels (removing the 56 pixels far from rain gauges hardly
    changed the cluster means). The 19 mask pixels without E-OBS data are left out of the
    precipitation panels.

Output:
    figures\\soil\\trend_by_texture\\trend_by_<fraction>_tercile_<product>_clusters_5y.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\plot_trend_by_texture.py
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
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from soil.plots import plot_trend_by_texture_tercile  # noqa: E402
from soil.texture import tercile_labels  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
FRACTIONS = ["clay", "sand", "silt"]
TREND_WINDOW_YEARS = 5
N_CLUSTERS = 3
DAYS_PER_YEAR = 365.25
TEXTURE_PATH = config.SOIL_PROCESSED_DIR / "soilgrids_texture_0-5cm_025deg.nc"
OUT_DIR = config.FIGURES_DIR / "soil" / "trend_by_texture"

# ---------------- 1. Texture and E-OBS precipitation trend ----------------
texture = xr.open_dataset(TEXTURE_PATH)
rain_path = config.CLIMATE_STL_RESULTS / f"eobs_rr_monthly_stl_{TREND_WINDOW_YEARS}y.nc"
rain_trend = load_stl_cube(str(rain_path))["trend"]

# ---------------- 2. One clustering per product, one figure per fraction ----------------
for product in PRODUCTS_TO_RUN:
    soil_trend = load_stl_cube(stl_result_path(product, TREND_WINDOW_YEARS))["trend"]
    soil_curves, valid = pixel_curves(soil_trend)
    soil_curves = centred_curves(soil_curves)
    labels = relabel_by_size(cut_tree(ward_linkage(soil_curves), N_CLUSTERS))
    cluster_map = values_to_map(labels, valid)
    print(f"{product}: cluster sizes {np.bincount(labels).tolist()}")

    # Precipitation curves on the same pixels and in the same order as the soil moisture curves
    rain_values = rain_trend.transpose("time", "lat", "lon").values.astype("float64")
    rain_curves = rain_values[:, valid].T
    with_rain = np.isfinite(rain_curves).all(axis=1)
    rain_curves[with_rain] = centred_curves(rain_curves[with_rain]) * DAYS_PER_YEAR
    print(f"   pixels without E-OBS data: {int((~with_rain).sum())}")

    product_label = PRODUCTS[product]["label"]
    columns = [
        {"title": f"{product_label} soil moisture", "units": "m³ m⁻³", "curves": soil_curves,
         "use": np.ones(len(labels), dtype=bool)},
        {"title": "E-OBS precipitation", "units": "mm per year", "curves": rain_curves, "use": with_rain},
    ]
    for fraction in FRACTIONS:
        fraction_values = texture[f"{fraction}_mean"].values[valid]
        if not np.isfinite(fraction_values).all():
            raise ValueError(f"{fraction}: some clustered pixels have no SoilGrids data")
        terciles, edges = tercile_labels(fraction_values, labels)
        for cluster in edges:
            print(f"   {fraction}, cluster {cluster + 1}: tercile edges {edges[cluster][0]:.1f} and "
                  f"{edges[cluster][1]:.1f} %; pixels per tercile "
                  f"{np.bincount(terciles[labels == cluster], minlength=3).tolist()}")
        title = (f"STL trend ({TREND_WINDOW_YEARS} years, 2010-2024), centred, by {fraction} tercile inside "
                 f"each Ward cluster of the {product_label} soil moisture trend")
        path = OUT_DIR / f"trend_by_{fraction}_tercile_{product}_clusters_{TREND_WINDOW_YEARS}y.png"
        print("saved:", plot_trend_by_texture_tercile(
            soil_trend["time"].values, soil_trend["lat"].values, soil_trend["lon"].values,
            cluster_map, values_to_map(terciles, valid), values_to_map(fraction_values, valid),
            labels, terciles, fraction_values, fraction, columns, title, str(path)))
