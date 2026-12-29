"""
Maps of the slope of the STL trend (each window, each pixel), next to the slope contributed by
component 3 (C3) of the ROCK-PCA of the CCI monthly zanom anomalies.

6 figures = 2 slope estimators x 3 ways of handling the year 2010:
  estimators : "theilsen" (Theil-Sen) and "ols" (least-squares line)
  periods    : "2010-2024"      existing STL trend, slope fitted over 2010-2024
               "2011-2024_fit"  existing STL trend (computed with 2010), slope fitted over 2011-2024
               "2011-2024_stl"  STL recomputed with 2011-2024 only (in memory, not saved), slope 2011-2024
Each figure: one row per product, one column per window (1, 3, 5, 7 years), all with the same colour
scale (shared by the 6 figures: symmetric, 98th percentile of |slope|); plus the C3 map (same
estimator; 2010-2024 or 2011-2024, since C3 itself cannot be recomputed without 2010), with its own
scale and units (zanom: standard deviations per decade). With "ols" and 2010-2024 the C3 map is panel
(c) of figures/rock_pca/06_interpretacion/c3_vs_tendencia.png (there in std per year).

Output: figures\\stl\\02_slopes\\stl_trend_slopes_<estimator>_<period>.png
It prints the colour limits and the figures saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\plot_stl_slopes.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca.component_parts import (complex_pcs, component_part, load_zanom_and_rockpca,  # noqa: E402
                                      pixel_coefficients, values_to_map)
from stl_tools import plots  # noqa: E402
from stl_tools.data import PRODUCTS, load_cube, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years, window_name  # noqa: E402
from stl_tools.results import load_stl_cube, stl_result_path, verify_stl_cube  # noqa: E402
from stl_tools.slopes import slope_map, slope_per_decade  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
ESTIMATORS = ["theilsen", "ols"]
PERIODS = ["2010-2024", "2011-2024_fit", "2011-2024_stl"]
C3 = 3                                    # ROCK-PCA component of CCI zanom shown on the right
OUT_DIR = config.FIGURES_DIR / "stl" / "02_slopes"
ESTIMATOR_LABEL = {"theilsen": "Theil-Sen", "ols": "least-squares"}
PERIOD_LABEL = {"2010-2024": "2010-2024",
                "2011-2024_fit": "2011-2024 (STL with 2010, fit without 2010)",
                "2011-2024_stl": "2011-2024 (STL recomputed without 2010)"}

# ---------------- 1. STL trends ----------------
# trends[(product, years)]: existing STL trend (2010-2024)
# trends_2011[(product, years)]: STL recomputed with 2011-2024 only (kept in memory, not saved)
trends = {}
trends_2011 = {}
mask = load_mask()
for product in PRODUCTS_TO_RUN:
    cube_2011 = load_cube(product, mask).sel(time=slice("2011-01-01", None))
    for years in TREND_WINDOWS_YEARS:
        trends[(product, years)] = load_stl_cube(stl_result_path(product, years))["trend"]
        decomposition = stl_cube(cube_2011, trend_window_from_years(years))
        verify_stl_cube(decomposition, cube_2011)
        trends_2011[(product, years)] = decomposition["trend"]

# ---------------- 2. Slope maps of the STL trend ----------------
slopes = {}   # slopes[(estimator, period, product, years)] -> (lat, lon) DataArray
for estimator in ESTIMATORS:
    for product in PRODUCTS_TO_RUN:
        for years in TREND_WINDOWS_YEARS:
            trend = trends[(product, years)]
            slopes[(estimator, "2010-2024", product, years)] = slope_map(trend, estimator)
            slopes[(estimator, "2011-2024_fit", product, years)] = slope_map(trend, estimator, start="2011-01-01")
            slopes[(estimator, "2011-2024_stl", product, years)] = slope_map(trends_2011[(product, years)], estimator)

# ---------------- 3. Slope contributed by C3 of CCI zanom ----------------
anomalies, valid, lat, lon, result = load_zanom_and_rockpca("cci")
reference = slopes[("theilsen", "2010-2024", "era5", TREND_WINDOWS_YEARS[0])]
if not (np.allclose(lat, reference["lat"].values) and np.allclose(lon, reference["lon"].values)):
    raise ValueError("zanom grid differs from the STL grid")
pcs = complex_pcs(result)
c3_part = component_part(pcs, pixel_coefficients(pcs, anomalies), C3)     # (time, valid pixel)

c3_slopes = {}   # c3_slopes[(estimator, first month index)]: 0 = from 2010, 12 = from 2011
for estimator in ESTIMATORS:
    for first_month in [0, 12]:
        values = []
        for p in range(c3_part.shape[1]):
            values.append(slope_per_decade(c3_part[first_month:, p], estimator))
        c3_slopes[(estimator, first_month)] = xr.DataArray(values_to_map(np.array(values), valid),
                                                           dims=("lat", "lon"),
                                                           coords={"lat": reference["lat"].values,
                                                                   "lon": reference["lon"].values})

# ---------------- 4. Colour scales shared by all figures ----------------
all_slopes = np.stack([s.values for s in slopes.values()])
all_c3 = np.stack([s.values for s in c3_slopes.values()])
limit = float(np.nanpercentile(np.abs(all_slopes), 98))
c3_limit = float(np.nanpercentile(np.abs(all_c3), 98))
print(f"colour limits: STL trend slope +-{limit:.4f} m3/m3 per decade; C3 +-{c3_limit:.3f} std per decade")

# ---------------- 5. Figures ----------------
for estimator in ESTIMATORS:
    for period in PERIODS:
        maps = {}
        for product in PRODUCTS_TO_RUN:
            maps[PRODUCTS[product]["label"]] = {}
            for years in TREND_WINDOWS_YEARS:
                maps[PRODUCTS[product]["label"]][window_name(years)] = slopes[(estimator, period, product, years)]

        if period == "2010-2024":
            c3_map = c3_slopes[(estimator, 0)]
            c3_period = "2010-2024"
        else:
            c3_map = c3_slopes[(estimator, 12)]
            c3_period = "2011-2024"

        path = plots.plot_slope_maps(
            maps, c3_map, limit, c3_limit,
            title=f"{ESTIMATOR_LABEL[estimator]} slope of the STL trend, {PERIOD_LABEL[period]}",
            side_title=f"CCI zanom C3: contributed slope\n({ESTIMATOR_LABEL[estimator]}, {c3_period})",
            path=str(OUT_DIR / f"stl_trend_slopes_{estimator}_{period}.png"))
        print("saved:", path)

# ---------------- 6. Thesis figure: main window, with and without 2010 ----------------
# Theil-Sen, 5-year window, one row per product and two columns: 2010-2024 and 2011-2024 with STL
# recomputed without 2010. Same colour scale as the other figures. No C3 map (it is in the ROCK PCA section).
THESIS_WINDOW_YEARS = 5
THESIS_PERIODS = {"2010-2024": "2010–2024", "2011-2024_stl": "2011–2024 (STL recomputed without 2010)"}
thesis_maps = {}
for product in PRODUCTS_TO_RUN:
    thesis_maps[PRODUCTS[product]["label"]] = {}
    for period, column_label in THESIS_PERIODS.items():
        thesis_maps[PRODUCTS[product]["label"]][column_label] = slopes[("theilsen", period, product,
                                                                        THESIS_WINDOW_YEARS)]
path = plots.plot_slope_maps(
    thesis_maps, None, limit, None,
    title=f"Theil-Sen slope of the STL trend ({window_name(THESIS_WINDOW_YEARS)} window), with and without 2010",
    side_title=None,
    path=str(OUT_DIR / f"stl_trend_slopes_theilsen_{THESIS_WINDOW_YEARS}y_with_without_2010.png"),
    show_title=False)   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
print("saved:", path)

# ---------------- 7. Numbers for the thesis ----------------
# Regions as in the comparison with the climate variables (climate/regions.py): south < 38.5 N without the
# Mediterranean region, north >= 40 N. Natural Earth admin_1 units must have been downloaded
# (08_climate/01_download/download_admin_regions.py).
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402

lat_grid = reference["lat"].values
lon_grid = reference["lon"].values
pixels = np.isfinite(reference.values)
regions = region_masks(lat_grid, lon_grid, pixels,
                       nearest_unit_names(lat_grid, lon_grid, pixels, read_admin_units(MASK_COUNTRIES)))
print("\npixels per region:", {name: int(m.sum()) for name, m in regions.items()})


def map_correlation(map_a, map_b):
    """Spatial (Pearson) correlation between two slope maps over the pixels valid in both."""
    a = map_a.values
    b = map_b.values
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[both], b[both])[0, 1])


for estimator in ESTIMATORS:
    for period in ["2010-2024", "2011-2024_stl"]:
        print(f"\n[{ESTIMATOR_LABEL[estimator]}, {PERIOD_LABEL[period]}, window {THESIS_WINDOW_YEARS} years]")
        era5_map = slopes[(estimator, period, "era5", THESIS_WINDOW_YEARS)]
        cci_map = slopes[(estimator, period, "cci", THESIS_WINDOW_YEARS)]
        print(f"  spatial correlation ERA5-Land vs CCI: {map_correlation(era5_map, cci_map):.2f}")
        for product in PRODUCTS_TO_RUN:
            values = slopes[(estimator, period, product, THESIS_WINDOW_YEARS)].values
            line = (f"  {PRODUCTS[product]['label']}: {100 * np.mean(values[pixels] < 0):.0f} % of pixels with "
                    "negative slope; median slope (m3/m3 per decade):")
            for region_name in ["south", "north", "mediterranean"]:
                line = line + f" {region_name} {np.median(values[regions[region_name]]):+.4f}"
            print(line)

# Window sensitivity: correlation of the map of each window with the 5-year map (all products, estimators
# and periods), and Theil-Sen against least squares (same product, window and period)
window_correlations = []
estimator_correlations = []
for product in PRODUCTS_TO_RUN:
    for period in PERIODS:
        for estimator in ESTIMATORS:
            for years in TREND_WINDOWS_YEARS:
                if years != THESIS_WINDOW_YEARS:
                    window_correlations.append(map_correlation(slopes[(estimator, period, product, years)],
                                                               slopes[(estimator, period, product,
                                                                       THESIS_WINDOW_YEARS)]))
        for years in TREND_WINDOWS_YEARS:
            estimator_correlations.append(map_correlation(slopes[("theilsen", period, product, years)],
                                                          slopes[("ols", period, product, years)]))
print(f"\ncorrelation of each window's map with the {THESIS_WINDOW_YEARS}-year map: "
      f"{min(window_correlations):.2f} to {max(window_correlations):.2f} ({len(window_correlations)} cases)")
print(f"correlation Theil-Sen vs least-squares maps: {min(estimator_correlations):.2f} to "
      f"{max(estimator_correlations):.2f} ({len(estimator_correlations)} cases)")
