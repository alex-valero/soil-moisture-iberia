"""
STL trend curves of soil moisture and of the E-OBS variables (precipitation, mean and maximum
temperature), with the pixels split by the Ward clusters of the soil moisture trend. It shows whether
each group of pixels that soil moisture separates also has its own shape in precipitation and temperature.

Choices (decided on 11-nov-2026; the 1-year window added on 18-nov-2026):
  - Trend windows 5 years (61 months) and 1 year (13 months), STL of 2010-2024 (the saved ones). With
    1 year the edges are much less affected and wet and dry years are seen one by one.
  - Clusters: the same Ward clustering as 06_clustering/plot_ward_clusters.py (STL trend of the 1000
    pixels of the mask, centred curves, Euclidean distance, Ward, 3 clusters numbered by size), done
    again here with the same functions (the labels are not saved), with the SAME window as the curves
    (so the 1-year clusters are not the 5-year ones). ERA5-Land and CCI separately: each figure uses the
    clusters and the soil moisture of one product.
  - Curves CENTRED (each pixel minus its own mean in time), as in the clustering. Cluster mean = simple
    mean of the pixel curves.
  - Precipitation in mm per year (mean daily rate x 365.25), as in plot_regional_trend_curves.py; two
    figures per product: with all pixels and without the 56 pixels flagged as far from every rain gauge.
  - The 19 pixels of the mask without E-OBS data are left out of the E-OBS panels (they stay in the
    clustering and in the soil moisture panels).

Output:
    figures\\climate\\by_soil_moisture_cluster\\trend_by_<product>_cluster_<window>y_rr_all_pixels.png
    figures\\climate\\by_soil_moisture_cluster\\trend_by_<product>_cluster_<window>y_rr_without_flagged.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_trend_by_soil_moisture_cluster.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [5, 1]
N_CLUSTERS = 3
DAYS_PER_YEAR = 365.25
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "by_soil_moisture_cluster"

flagged_map = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1

for window_years in TREND_WINDOWS_YEARS:
    print(f"\n===== window {window_years} year(s)")
    # ---------------- 1. E-OBS STL trends of this window ----------------
    eobs_trends = {}
    for var in ["rr", "tg", "tx"]:
        path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{window_years}y.nc"
        eobs_trends[var] = load_stl_cube(str(path))["trend"]

    # ---------------- 2. One clustering and two figures per product ----------------
    for product in PRODUCTS_TO_RUN:
        soil_trend = load_stl_cube(stl_result_path(product, window_years))["trend"]
        soil_curves, valid = pixel_curves(soil_trend)
        soil_curves = centred_curves(soil_curves)
        labels = relabel_by_size(cut_tree(ward_linkage(soil_curves), N_CLUSTERS))
        cluster_map = values_to_map(labels, valid)
        print(f"{product}: cluster sizes {np.bincount(labels).tolist()}")

        # E-OBS curves on the same pixels and in the same order as the soil moisture curves
        eobs_curves = {}
        for var in ["rr", "tg", "tx"]:
            values = eobs_trends[var].transpose("time", "lat", "lon").values.astype("float64")
            eobs_curves[var] = values[:, valid].T
        with_eobs_data = np.isfinite(eobs_curves["rr"]).all(axis=1)
        flagged = flagged_map[valid]
        print(f"   pixels without E-OBS data: {int((~with_eobs_data).sum())}; flagged: {int(flagged.sum())}")
        for var in ["rr", "tg", "tx"]:
            rows_with_data = eobs_curves[var][with_eobs_data]
            eobs_curves[var][with_eobs_data] = centred_curves(rows_with_data)
        rain_curves = eobs_curves["rr"] * DAYS_PER_YEAR

        product_label = PRODUCTS[product]["label"]
        rain_versions = {
            "all_pixels": ("E-OBS precipitation", with_eobs_data),
            "without_flagged": ("E-OBS precipitation, without flagged", with_eobs_data & ~flagged),
        }
        time = soil_trend["time"].values
        window_text = f"{window_years} years"
        if window_years == 1:
            window_text = "1 year"
        for version in rain_versions:
            rain_title, rain_use = rain_versions[version]
            columns = [
                {"title": f"{product_label} soil moisture", "units": "m³ m⁻³", "curves": soil_curves,
                 "use": np.ones(len(labels), dtype=bool)},
                {"title": rain_title, "units": "mm per year", "curves": rain_curves, "use": rain_use},
                {"title": "E-OBS mean temperature (tg)", "units": "°C", "curves": eobs_curves["tg"],
                 "use": with_eobs_data},
                {"title": "E-OBS maximum temperature (tx)", "units": "°C", "curves": eobs_curves["tx"],
                 "use": with_eobs_data},
            ]
            title = (f"STL trend ({window_text}, 2010-2024), centred, by Ward cluster of the "
                     f"{product_label} soil moisture trend ({window_text}, {N_CLUSTERS} clusters)")
            path = OUT_DIR / f"trend_by_{product}_cluster_{window_years}y_rr_{version}.png"
            print("saved:", plots_soil_moisture_vs_climate.plot_trend_curves_by_cluster(
                time, soil_trend["lat"].values, soil_trend["lon"].values, cluster_map, labels, columns, title,
                str(path)))
