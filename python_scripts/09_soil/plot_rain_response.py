"""
Figures of the drought penalty (hypothesis H4, steps 6 and 7 of the method agreed on
16-nov-2026): how much the previous year's rain still shows in soil moisture, beyond the rain of the
last 3 months.

Two measures per pixel:
  - c      residual = c0 + c * D (m3/m3 per mm/day of D).
  - c / b  c divided by the response to the rain of the last 3 months (no units): how much 1 mm/day of
           rain in the previous year weighs compared with 1 mm/day of recent rain. It removes how much
           soil moisture moves at all in each pixel and product, so it is the one to compare between
           pixels and between products (decided on 16-nov-2026).

Choices (decided on 16-nov-2026):
  - CCI is the main product; ERA5-Land (no crust or cracks, but soil memory) in separate figures, as a
    control. No CCI - ERA5-Land difference figure.
  - Maps of c and of c / b, with and without the linear trend removed.
  - Scatter of c / b against clay, sand and silt (SoilGrids 2.0, 0-5 cm), inside each region (south,
    Mediterranean, north; climate/regions.py). In each panel, the Spearman correlation (descriptive,
    no p-value: neighbouring pixels are not independent); for CCI with and without the 81 pixels without
    any real observation, which are drawn as empty circles.

Colour scales: symmetric, the 98th percentile of |value|. c: one scale per product (c is not comparable
between products). c / b: one scale shared by both products. Values beyond are drawn with the end colour.

Input:
    Data\\SM\\processed\\soil\\rain_response_<product>_2011-2024.nc   (run_rain_response.py)
    Data\\SM\\processed\\soil\\soilgrids_texture_0-5cm_025deg.nc      (aggregate_soilgrids.py)
Output:
    figures\\soil\\rain_response\\<product>_penalty_maps.png
    figures\\soil\\rain_response\\<product>_penalty_ratio_vs_texture_<version>.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\plot_rain_response.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import spearmanr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402
from soil.plots import plot_penalty_maps, plot_penalty_vs_texture  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_PLOT = {"cci": "ESA CCI SM", "era5": "ERA5-Land"}
VERSIONS = {"c": "trend not removed", "c_detrended": "linear trend removed"}
FRACTIONS = ["clay", "sand", "silt"]
REGION_NAMES = ["south", "mediterranean", "north"]
COLOR_PERCENTILE = 98
PRODUCT_COLORS = {"cci": "#2a78d6", "era5": "#e07b00"}
TEXTURE_PATH = config.SOIL_PROCESSED_DIR / "soilgrids_texture_0-5cm_025deg.nc"
OUT_DIR = config.FIGURES_DIR / "soil" / "rain_response"


def symmetric_limit(maps):
    """98th percentile of |value| over all the finite values of a list of maps."""
    values = []
    for one_map in maps:
        values.append(np.abs(one_map[np.isfinite(one_map)]))
    return float(np.percentile(np.concatenate(values), COLOR_PERCENTILE))


def spearman_text(x, y):
    """Spearman correlation as text, or '-' if there are fewer than 10 pixels."""
    if len(x) < 10:
        return "-"
    return f"{spearmanr(x, y)[0]:+.2f}"


# ---------------- 1. Read: c and c / b for each product and version ----------------
results = {}
for product in PRODUCTS_TO_PLOT:
    results[product] = xr.open_dataset(config.SOIL_PROCESSED_DIR / f"rain_response_{product}_2011-2024.nc")
texture = xr.open_dataset(TEXTURE_PATH)
lat = texture["lat"].values
lon = texture["lon"].values
mask = texture["iberia_mask"].values == 1
no_observations = results["cci"]["no_cci_observations"].values == 1

c_maps = {}
ratio_maps = {}
for product in PRODUCTS_TO_PLOT:
    b_map = results[product]["b"].values
    for version in VERSIONS:
        c_maps[(product, version)] = results[product][version].values
        ratio_maps[(product, version)] = results[product][version].values / b_map

all_ratio_maps = []
for key in ratio_maps:
    all_ratio_maps.append(ratio_maps[key])
ratio_limit = symmetric_limit(all_ratio_maps)
print(f"colour limit of c / b (both products): {ratio_limit:.2f}")

# ---------------- 2. Step 6: maps of c and c / b, one figure per product ----------------
column_labels = []
for version in VERSIONS:
    column_labels.append(VERSIONS[version])
for product in PRODUCTS_TO_PLOT:
    product_c_maps = []
    product_ratio_maps = []
    for version in VERSIONS:
        product_c_maps.append(c_maps[(product, version)])
        product_ratio_maps.append(ratio_maps[(product, version)])
    c_limit = symmetric_limit(product_c_maps)
    print(f"{product}: colour limit of c {c_limit:.4f} m3/m3 per mm/day")
    rows = [
        {"label": "c", "units": "c (m³ m⁻³ per mm/day)", "limit": c_limit, "maps": product_c_maps},
        {"label": "c / b", "units": "c / b (no units)", "limit": ratio_limit, "maps": product_ratio_maps},
    ]
    flagged = None
    note = ""
    if product == "cci":
        flagged = no_observations
        note = "\nBlack dots: CCI pixels without any real observation."
    title = (f"{PRODUCTS_TO_PLOT[product]}: drought penalty per pixel, monthly anomalies, 2011-03 to 2024-12\n"
             f"residual = c0 + c * D (D = rain anomaly of the 12 months before); b = response to the rain "
             f"of the last 3 months{note}")
    print("saved:", plot_penalty_maps(lat, lon, rows, column_labels, flagged, title,
                                      str(OUT_DIR / f"{product}_penalty_maps.png")))

# ---------------- 3. Step 7: c / b against texture, by region ----------------
regions = region_masks(lat, lon, mask, nearest_unit_names(lat, lon, mask, read_admin_units(MASK_COUNTRIES)))
for name in REGION_NAMES:
    print(f"{name}: {int(regions[name].sum())} pixels ({int((regions[name] & no_observations).sum())} "
          "without CCI observations)")

for product in PRODUCTS_TO_PLOT:
    for version in VERSIONS:
        ratio_map = ratio_maps[(product, version)]
        panels = {}
        for region in REGION_NAMES:
            with_data = regions[region] & np.isfinite(ratio_map)
            for fraction in FRACTIONS:
                fraction_map = texture[f"{fraction}_mean"].values
                if product == "cci":
                    observed = with_data & ~no_observations
                    not_observed = with_data & no_observations
                    series = [
                        {"x": fraction_map[observed], "y": ratio_map[observed], "label": "ESA CCI SM",
                         "color": PRODUCT_COLORS[product], "hollow": False},
                        {"x": fraction_map[not_observed], "y": ratio_map[not_observed],
                         "label": "pixels without CCI observations", "color": PRODUCT_COLORS[product],
                         "hollow": True},
                    ]
                    note = (f"Spearman: all {spearman_text(fraction_map[with_data], ratio_map[with_data])}, "
                            f"without them {spearman_text(fraction_map[observed], ratio_map[observed])}")
                else:
                    series = [{"x": fraction_map[with_data], "y": ratio_map[with_data],
                               "label": PRODUCTS_TO_PLOT[product], "color": PRODUCT_COLORS[product],
                               "hollow": False}]
                    note = f"Spearman: {spearman_text(fraction_map[with_data], ratio_map[with_data])}"
                panels[(region, fraction)] = {"series": series, "note": note}
        title = (f"{PRODUCTS_TO_PLOT[product]}: drought penalty c / b against soil texture "
                 f"(SoilGrids 2.0, 0-5 cm), by region ({VERSIONS[version]})")
        path = OUT_DIR / f"{product}_penalty_ratio_vs_texture_{version}.png"
        print("saved:", plot_penalty_vs_texture(REGION_NAMES, FRACTIONS, panels, "c / b", title, str(path)))
