"""
Soil moisture (ERA5-Land and CCI GAPFILLED, one figure each) and E-OBS precipitation of 1991-2024 for each
Ward cluster of the soil moisture trend of that product (1-year window; clusters of 2010-2024 or of
1991-2024, see CLUSTER_PERIOD): does soil moisture follow
rain also before 2010, and how does 2010-2024 look in the longer context? (step 3 of the check of wet years,
decided on 18-nov-2026; CCI added the same day)

Choices (decided on 18-nov-2026):
  - Soil moisture 1991-2024: ERA5-Land monthly product (checked: identical to our 2010-2024 series built
    from hourly values) and CCI GAPFILLED (1991-2009 added with the same method; 2010 checked), STL with
    1- and 5-year windows (05_stl/run_stl_1991_2024.py).
  - Same clusters as for 2010-2024: Ward of the soil moisture STL trend of each product, 1-year window
    (as plot_trend_by_soil_moisture_cluster.py); not recomputed with 1991-2024.
  - Changed on 16-dec-2026: the clusters can also be computed on the 1991-2024 trend (1-year window),
    CLUSTER_PERIOD = "1991-2024". With 34 years the 1-year trend holds about 30 wet and dry episodes, so the
    regions are more stable; the 2010-2024 figures are kept in the main folder, the 1991-2024 ones go to the
    subfolder clusters_1991_2024.
  - CCI before 2007 has fewer satellites and more gap-filling: the yearly mean observed fraction (gapmask)
    of each cluster is printed, to read the early years with care.
  - In each panel: bars = hydrological-year (October-September) mean soil moisture / total rain,
    1991/92 to 2023/24; line = STL trend, 1 year; dashed = STL trend, 5 years. All centred on 1991-2024
    (minus their mean over the period), so "0" is the 1991-2024 mean.
  - Rain: E-OBS, the same STL settings, computed here on 1991-2024 (not saved), in mm per year (mean daily
    rate x 365.25) for the trends; all pixels with E-OBS data (the 56 flagged pixels hardly change the
    cluster means, plot_long_rain_by_soil_moisture_cluster.py).
  - Cluster values: simple mean of the pixels of the cluster (with E-OBS data for rain).

  - Also (added on 30-nov-2026): each product with the clusters of the OTHER product, to compare
    the two products on the same pixels.
  - Thesis figures (Section 4.5, 17-dec-2026): only with CLUSTER_PERIOD = "1991-2024", each product with
    its own clusters, without the title and with the group colours of the thesis (THESIS_WARD_COLORS), and a
    map of the clusters of 2010-2024 and of 1991-2024 (1-year window) of both products. The script prints
    how many pixels of each 1991-2024 cluster are in the 2010-2024 cluster with which it shares most pixels,
    the correlation between the mean 1-year trends of the clusters of the two products (to pair them), and
    the hydrological-year values of each cluster.

Output:
    figures\\climate\\long_rain\\[clusters_1991_2024\\]soil_moisture_rain_1991_2024_by_<product>_cluster_1y.png  (own clusters)
    figures\\climate\\thesis\\thesis_long_soil_moisture_rain_<product>_ward1y_1991_2024.png  (thesis)
    figures\\clustering\\04_hierarchical\\thesis_ward_groups_1y_2010_2024_vs_1991_2024.png  (thesis)
    figures\\climate\\long_rain\\[clusters_1991_2024\\]soil_moisture_<soil>_rain_1991_2024_by_<other>_cluster_1y.png  (clusters of
    the other product)
    figures\\climate\\thesis\\thesis_long_soil_moisture_<soil>_rain_by_<other>_ward1y_1991_2024.png  (thesis
    version of the crossed figures, appendix; only with CLUSTER_PERIOD = "1991-2024")

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\plot_long_soil_moisture_rain_by_cluster.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from clustering.dbscan import relabel_by_size  # noqa: E402
from clustering.hierarchical import centred_curves, cut_tree, ward_linkage  # noqa: E402
from clustering.plots import THESIS_WARD_COLORS, plot_group_maps  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from clustering.shape import pixel_curves, values_to_map  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
SOIL_MOISTURE = {
    "era5": (config.MONTHLY_DIR / "era5_monthly_1991_2024.nc", "swvl1", "ERA5-Land soil moisture"),
    "cci": (config.MONTHLY_DIR / "cci_monthly_1991_2024.nc", "sm", "ESA CCI SM (GAPFILLED) soil moisture"),
}
WINDOWS_YEARS = [1, 5]
CLUSTER_WINDOW_YEARS = 1
CLUSTER_PERIOD = "1991-2024"            # "2010-2024" (clusters used until 16-dec-2026) or "1991-2024"
N_CLUSTERS = 3
DAYS_PER_YEAR = 365.25
FIRST_HYDROLOGICAL_YEAR = 1992          # October 1991 - September 1992
LAST_HYDROLOGICAL_YEAR = 2024           # October 2023 - September 2024
SOIL_MOISTURE_PERIOD = ("2010-01-01", "2024-12-31")
OUT_DIR = config.FIGURES_DIR / "climate" / "long_rain"
if CLUSTER_PERIOD == "1991-2024":
    OUT_DIR = OUT_DIR / "clusters_1991_2024"
OUT_DIR.mkdir(parents=True, exist_ok=True)
THESIS_DIR = config.FIGURES_DIR / "climate" / "thesis"
GROUP_MAPS_PATH = (config.FIGURES_DIR / "clustering" / "04_hierarchical"
                   / "thesis_ward_groups_1y_2010_2024_vs_1991_2024.png")


def hydrological_year_values(cube, times, years, use_sum, days):
    """
    Value of each hydrological year (October of the year before to September) for each pixel:
    the sum of (monthly value x days of the month) if use_sum, otherwise the mean of the 12 months.
    cube: (n_months, lat, lon). Returns (n_years, lat, lon).
    """
    hydrological_year = times.year.values + (times.month.values >= 10)
    result = np.full((len(years),) + cube.shape[1:], np.nan)
    for i in range(len(years)):
        rows = hydrological_year == years[i]
        if rows.sum() != 12:
            raise ValueError(f"hydrological year {years[i]} does not have 12 months")
        if use_sum:
            result[i] = (cube[rows] * days[rows][:, None, None]).sum(axis=0)
        else:
            result[i] = cube[rows].mean(axis=0)
    return result


# ---------------- 1. Rain 1991-2024 (the same for both products) ----------------
mask = load_mask()
rain = xr.open_dataset(config.CLIMATE_PROCESSED / "eobs_rr_monthly_1991_2024.nc")["rr"].astype("float64").load()
rain = apply_mask(rain, mask)
times = pd.DatetimeIndex(rain["time"].values)
days = times.days_in_month.values.astype("float64")
years = np.arange(FIRST_HYDROLOGICAL_YEAR, LAST_HYDROLOGICAL_YEAR + 1)
rain_trends = {}
for window in WINDOWS_YEARS:
    decomposition = stl_cube(rain, trend_window_from_years(window))
    verify_stl_cube(decomposition, rain)
    rain_trends[window] = decomposition["trend"].values * DAYS_PER_YEAR
rain_years = hydrological_year_values(rain.values, times, years, use_sum=True, days=days)

# ---------------- 2. Clusters of both products (1-year window, CLUSTER_PERIOD) ----------------
cluster_maps = {}
cluster_mean_curves = {}
lat = None
lon = None
for product in SOIL_MOISTURE:
    if CLUSTER_PERIOD == "1991-2024":
        cluster_path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{CLUSTER_WINDOW_YEARS}y.nc"
    else:
        cluster_path = stl_result_path(product, CLUSTER_WINDOW_YEARS)
    cluster_trend = load_stl_cube(str(cluster_path))["trend"]
    curves, valid = pixel_curves(cluster_trend)
    labels = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves)), N_CLUSTERS))
    cluster_maps[product] = values_to_map(labels, valid)
    # mean centred 1-year trend of each cluster, to pair the clusters of the two products
    centred = centred_curves(curves)
    cluster_mean_curves[product] = []
    for c in range(N_CLUSTERS):
        cluster_mean_curves[product].append(centred[labels == c].mean(axis=0))
    lat = cluster_trend["lat"].values
    lon = cluster_trend["lon"].values
    print(f"{product} cluster sizes {np.bincount(labels).tolist()}")

# Pairing of the clusters of the two products: correlation between their mean 1-year trends
print("correlation between the mean 1-year trends of the clusters (rows: ERA5-Land, columns: CCI):")
for c_era5 in range(N_CLUSTERS):
    text = ""
    for c_cci in range(N_CLUSTERS):
        r = np.corrcoef(cluster_mean_curves["era5"][c_era5], cluster_mean_curves["cci"][c_cci])[0, 1]
        text += f" {r:+.2f}"
    print(f"   ERA5-Land cluster {c_era5 + 1}:{text}")

# ---------------- 3. Soil moisture 1991-2024 of both products ----------------
soil_years = {}
soil_trends = {}
observed_years = None
for product in SOIL_MOISTURE:
    input_path, variable, soil_title = SOIL_MOISTURE[product]
    source = xr.open_dataset(input_path)
    soil = apply_mask(source[variable].astype("float64").load(), mask)
    if not (pd.DatetimeIndex(soil["time"].values) == times).all():
        raise ValueError("soil moisture and rain do not have the same months")
    soil_trends[product] = {}
    for window in WINDOWS_YEARS:
        path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{window}y.nc"
        soil_trends[product][window] = load_stl_cube(str(path))["trend"].values
    soil_years[product] = hydrological_year_values(soil.values, times, years, use_sum=False, days=days)
    if product == "cci":
        gapmask = apply_mask(source["gapmask"].astype("float64").load(), mask)
        observed_years = hydrological_year_values(gapmask.values, times, years, use_sum=False, days=days)

# ---------------- 4. Every soil moisture product with the clusters of every product ----------------
for cluster_product in SOIL_MOISTURE:
    cluster_map = cluster_maps[cluster_product]
    cluster_title = SOIL_MOISTURE[cluster_product][2].replace(" soil moisture", "")
    for soil_product in SOIL_MOISTURE:
        soil_title = SOIL_MOISTURE[soil_product][2]
        print()
        print(f"{soil_product} soil moisture, {cluster_product} clusters")
        panels = []
        for c in range(N_CLUSTERS):
            in_cluster = cluster_map == c
            with_rain = in_cluster & np.isfinite(rain.values).all(axis=0)
            soil_annual = soil_years[soil_product][:, in_cluster].mean(axis=1)
            rain_annual = rain_years[:, with_rain].mean(axis=1)
            soil_panel = {"units": "m³ m⁻³", "years": years, "annual": soil_annual - soil_annual.mean(),
                          "time": times,
                          "note": f"({int(in_cluster.sum())} pixels; mean {soil_annual.mean():.3f} m³ m⁻³)"}
            rain_panel = {"units": "mm per year", "years": years, "annual": rain_annual - rain_annual.mean(),
                          "time": times,
                          "note": f"({int(with_rain.sum())} pixels; mean year {rain_annual.mean():.0f} mm)"}
            for window in WINDOWS_YEARS:
                soil_curve = soil_trends[soil_product][window][:, in_cluster].mean(axis=1)
                rain_curve = rain_trends[window][:, with_rain].mean(axis=1)
                soil_panel[f"trend_{window}y"] = soil_curve - soil_curve.mean()
                rain_panel[f"trend_{window}y"] = rain_curve - rain_curve.mean()
            panels.append([soil_panel, rain_panel])
            print(f"cluster {c + 1}: {int(in_cluster.sum())} pixels")
            if soil_product == "cci":
                fractions = observed_years[:, in_cluster].mean(axis=1)
                text = ""
                for i in range(len(years)):
                    text += f" {years[i]}:{fractions[i]:.2f}"
                print(f"   mean observed fraction by hydrological year:{text}")

        title = (f"{soil_title.replace(' soil moisture', '')} soil moisture and E-OBS precipitation 1991-2024, "
                 f"centred on 1991-2024, by Ward cluster of the {cluster_title} soil moisture trend "
                 f"(1 year, {CLUSTER_PERIOD}); grey band: 2010-2024")
        if soil_product == cluster_product:
            name = f"soil_moisture_rain_1991_2024_by_{cluster_product}_cluster_1y.png"
        else:
            name = f"soil_moisture_{soil_product}_rain_1991_2024_by_{cluster_product}_cluster_1y.png"
        print("saved:", plots_soil_moisture_vs_climate.plot_long_series_by_cluster(
            lat, lon, cluster_map, panels, [soil_title, "E-OBS precipitation"], SOIL_MOISTURE_PERIOD, title,
            str(OUT_DIR / name)))
        # Thesis version (appendix) of the crossed figures: no title, colours of the cluster product
        if CLUSTER_PERIOD == "1991-2024" and soil_product != cluster_product:
            path = THESIS_DIR / f"thesis_long_soil_moisture_{soil_product}_rain_by_{cluster_product}_ward1y_1991_2024.png"
            print("saved:", plots_soil_moisture_vs_climate.plot_long_series_by_cluster(
                lat, lon, cluster_map, panels, [soil_title, "E-OBS precipitation"], SOIL_MOISTURE_PERIOD, "",
                str(path), colors=THESIS_WARD_COLORS[(cluster_product, CLUSTER_WINDOW_YEARS)], show_title=False))

# ---------------- 5. Thesis figures (only with the clusters of 1991-2024) ----------------
if CLUSTER_PERIOD == "1991-2024":
    # 5a. Clusters of 2010-2024 (1-year window) and overlap with those of 1991-2024
    group_maps = {}
    for product in SOIL_MOISTURE:
        trend_2010 = load_stl_cube(stl_result_path(product, CLUSTER_WINDOW_YEARS))["trend"]
        curves_2010, valid_2010 = pixel_curves(trend_2010)
        labels_2010 = relabel_by_size(cut_tree(ward_linkage(centred_curves(curves_2010)), N_CLUSTERS))
        map_2010 = values_to_map(labels_2010, valid_2010)
        colors = THESIS_WARD_COLORS[(product, CLUSTER_WINDOW_YEARS)]
        label = PRODUCTS[product]["label"]
        group_maps[f"{label}, 2010-2024"] = {"clusters": map_2010, "colors": colors}
        group_maps[f"{label}, 1991-2024"] = {"clusters": cluster_maps[product], "colors": colors}
        print(f"{product}: pixels of each 1991-2024 cluster in the 2010-2024 cluster with most of them")
        for c in range(N_CLUSTERS):
            in_cluster = cluster_maps[product] == c
            counts = []
            for c_2010 in range(N_CLUSTERS):
                counts.append(int((in_cluster & (map_2010 == c_2010)).sum()))
            best = int(np.argmax(counts))
            print(f"   1991-2024 cluster {c + 1} ({int(in_cluster.sum())} pixels): {counts[best]} in 2010-2024 "
                  f"cluster {best + 1} (all: {counts})")
    print("saved:", plot_group_maps(group_maps, lat, lon, "Ward groups of the 1-year STL trend, 2010-2024 and 1991-2024",
                                    str(GROUP_MAPS_PATH), n_columns=2, show_title=False))

    # 5b. Soil moisture and rain of each product with its own clusters, and the values of each cluster
    for product in SOIL_MOISTURE:
        cluster_map = cluster_maps[product]
        soil_title = SOIL_MOISTURE[product][2]
        panels = []
        for c in range(N_CLUSTERS):
            in_cluster = cluster_map == c
            with_rain = in_cluster & np.isfinite(rain.values).all(axis=0)
            soil_annual = soil_years[product][:, in_cluster].mean(axis=1)
            rain_annual = rain_years[:, with_rain].mean(axis=1)
            soil_panel = {"units": "m³ m⁻³", "years": years, "annual": soil_annual - soil_annual.mean(),
                          "time": times, "note": f"({int(in_cluster.sum())} pixels)"}
            rain_panel = {"units": "mm per year", "years": years, "annual": rain_annual - rain_annual.mean(),
                          "time": times, "note": f"({int(with_rain.sum())} pixels)"}
            for window in WINDOWS_YEARS:
                soil_curve = soil_trends[product][window][:, in_cluster].mean(axis=1)
                rain_curve = rain_trends[window][:, with_rain].mean(axis=1)
                soil_panel[f"trend_{window}y"] = soil_curve - soil_curve.mean()
                rain_panel[f"trend_{window}y"] = rain_curve - rain_curve.mean()
            panels.append([soil_panel, rain_panel])
            print(f"{product} cluster {c + 1}, hydrological years (soil moisture minus its mean, m3/m3; rain mm):")
            text = ""
            for i in range(len(years)):
                text += f" {years[i]}:{soil_annual[i] - soil_annual.mean():+.3f}/{rain_annual[i]:.0f}"
            print("  " + text)
        path = THESIS_DIR / f"thesis_long_soil_moisture_rain_{product}_ward1y_1991_2024.png"
        print("saved:", plots_soil_moisture_vs_climate.plot_long_series_by_cluster(
            lat, lon, cluster_map, panels, [soil_title, "E-OBS precipitation"], SOIL_MOISTURE_PERIOD, "",
            str(path), colors=THESIS_WARD_COLORS[(product, CLUSTER_WINDOW_YEARS)], show_title=False))
