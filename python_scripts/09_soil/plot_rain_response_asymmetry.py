"""
Figures of the asymmetric drought penalty (hypothesis H4): does coming from a dry period weigh more
than coming from a wet one? (run_rain_response_asymmetry.py)

  - Maps, one figure per product: c_dry / b, c_wet / b and asymmetry / b = (c_dry - c_wet) / b, without
    and with the straight line in time fitted together.
  - Scatter of asymmetry / b against clay, sand and silt (SoilGrids 2.0, 0-5 cm) inside each region,
    with the Spearman correlation (descriptive, no p-value); for CCI with and without the 81 pixels
    without any real observation (drawn as empty circles).

As in plot_rain_response.py: CCI is the main product and ERA5-Land a control in separate figures;
everything divided by b so that pixels and products can be compared. Colour scales: symmetric, 98th
percentile of |value|; c_dry / b and c_wet / b share one scale, the asymmetry has its own, both shared
by the two products.

Output:
    figures\\soil\\rain_response\\<product>_asymmetry_maps.png
    figures\\soil\\rain_response\\<product>_asymmetry_vs_texture_<version>.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\plot_rain_response_asymmetry.py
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
VERSIONS = {"no_time": "no time term", "with_time": "straight line in time fitted together"}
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


# ---------------- 1. Read ----------------
results = {}
for product in PRODUCTS_TO_PLOT:
    path = config.SOIL_PROCESSED_DIR / f"rain_response_asymmetry_{product}_2011-2024.nc"
    results[product] = xr.open_dataset(path)
texture = xr.open_dataset(TEXTURE_PATH)
lat = texture["lat"].values
lon = texture["lon"].values
mask = texture["iberia_mask"].values == 1
no_observations = results["cci"]["no_cci_observations"].values == 1

side_maps = []
asymmetry_maps = []
for product in PRODUCTS_TO_PLOT:
    for version in VERSIONS:
        side_maps.append(results[product][f"c_dry_over_b_{version}"].values)
        side_maps.append(results[product][f"c_wet_over_b_{version}"].values)
        asymmetry_maps.append(results[product][f"asymmetry_over_b_{version}"].values)
side_limit = symmetric_limit(side_maps)
asymmetry_limit = symmetric_limit(asymmetry_maps)
print(f"colour limits: c_dry / b and c_wet / b {side_limit:.2f}; asymmetry / b {asymmetry_limit:.2f}")

# ---------------- 2. Maps ----------------
column_labels = []
for version in VERSIONS:
    column_labels.append(VERSIONS[version])
for product in PRODUCTS_TO_PLOT:
    rows = []
    for name, label, limit in [("c_dry", "c_dry / b (came from a dry period)", side_limit),
                               ("c_wet", "c_wet / b (came from a wet period)", side_limit),
                               ("asymmetry", "(c_dry - c_wet) / b", asymmetry_limit)]:
        maps = []
        for version in VERSIONS:
            maps.append(results[product][f"{name}_over_b_{version}"].values)
        rows.append({"label": label, "units": "no units", "limit": limit, "maps": maps})
    flagged = None
    note = ""
    if product == "cci":
        flagged = no_observations
        note = "\nBlack dots: CCI pixels without any real observation."
    title = (f"{PRODUCTS_TO_PLOT[product]}: asymmetric drought penalty, residual = c0 + c_dry * min(D, 0) + "
             f"c_wet * max(D, 0), divided by b\nRed asymmetry: dry periods weigh more than wet ones{note}")
    print("saved:", plot_penalty_maps(lat, lon, rows, column_labels, flagged, title,
                                      str(OUT_DIR / f"{product}_asymmetry_maps.png")))

# ---------------- 3. Asymmetry against texture, by region ----------------
regions = region_masks(lat, lon, mask, nearest_unit_names(lat, lon, mask, read_admin_units(MASK_COUNTRIES)))
for product in PRODUCTS_TO_PLOT:
    for version in VERSIONS:
        values_map = results[product][f"asymmetry_over_b_{version}"].values
        panels = {}
        for region in REGION_NAMES:
            with_data = regions[region] & np.isfinite(values_map)
            for fraction in FRACTIONS:
                fraction_map = texture[f"{fraction}_mean"].values
                if product == "cci":
                    observed = with_data & ~no_observations
                    not_observed = with_data & no_observations
                    series = [
                        {"x": fraction_map[observed], "y": values_map[observed], "label": "ESA CCI SM",
                         "color": PRODUCT_COLORS[product], "hollow": False},
                        {"x": fraction_map[not_observed], "y": values_map[not_observed],
                         "label": "pixels without CCI observations", "color": PRODUCT_COLORS[product],
                         "hollow": True},
                    ]
                    note = (f"Spearman: all {spearman_text(fraction_map[with_data], values_map[with_data])}, "
                            f"without them {spearman_text(fraction_map[observed], values_map[observed])}")
                else:
                    series = [{"x": fraction_map[with_data], "y": values_map[with_data],
                               "label": PRODUCTS_TO_PLOT[product], "color": PRODUCT_COLORS[product],
                               "hollow": False}]
                    note = f"Spearman: {spearman_text(fraction_map[with_data], values_map[with_data])}"
                panels[(region, fraction)] = {"series": series, "note": note}
        title = (f"{PRODUCTS_TO_PLOT[product]}: asymmetry (c_dry - c_wet) / b against soil texture "
                 f"(SoilGrids 2.0, 0-5 cm), by region ({VERSIONS[version]})")
        path = OUT_DIR / f"{product}_asymmetry_vs_texture_{version}.png"
        print("saved:", plot_penalty_vs_texture(REGION_NAMES, FRACTIONS, panels, "(c_dry - c_wet) / b", title,
                                                str(path)))

# ---------------- 4. Regional medians (printed only) ----------------
print()
for product in PRODUCTS_TO_PLOT:
    for version in VERSIONS:
        line = f"{product:5s} {version:10s}"
        for region in REGION_NAMES:
            dry = results[product][f"c_dry_over_b_{version}"].values[regions[region]]
            wet = results[product][f"c_wet_over_b_{version}"].values[regions[region]]
            line += f" | {region}: dry {np.nanmedian(dry):+.2f}, wet {np.nanmedian(wet):+.2f}"
        print(line)
