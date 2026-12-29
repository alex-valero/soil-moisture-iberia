"""
Correlation in time, pixel by pixel, between the monthly anomalies of soil moisture (ERA5-Land, ESA CCI
GAPFILLED) and those of the E-OBS climate variables: do they go up and down together month by month?

Choices (decided on 10-nov-2026):
  - Monthly anomalies: each series minus the mean of its calendar month over 2010-2024 (as `anom`;
    climate/precipitation.py monthly_anomalies), then the period 2011-2024 (as in the E-OBS checks).
  - Climate series: precipitation of the same month, precipitation accumulated over 3 months (mean daily
    rate of the month and the 2 months before; the soil keeps the rain of previous months) and maximum
    temperature of the same month.
  - Pearson and Spearman (ranks; less sensitive to a few extreme months).
  - Pixels: those of the mask with E-OBS data (981); the 56 pixels far from every rain gauge are marked
    on the precipitation maps, and the regional medians are given with and without them.
  - Regional medians for the regions of climate/regions.py (south, mediterranean, north).
Descriptive only: no significance (the anomalies are autocorrelated).

Output:
    figures\\climate\\correlations\\soil_moisture_vs_eobs_anomalies_{pearson,spearman}.png
    Data\\climate\\processed\\soil_moisture_vs_eobs_anomaly_correlation_medians.csv

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\05_soil_moisture_vs_climate\\correlate_soil_moisture_climate.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_soil_moisture_vs_climate  # noqa: E402
from climate.precipitation import correlation_maps, monthly_anomalies  # noqa: E402
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402
from stl_tools.data import apply_mask, load_cube, load_mask  # noqa: E402

# ---------------- settings ----------------
START = "2011-01-01"
ACCUMULATION_MONTHS = 3
SOIL_MOISTURE_PRODUCTS = ["era5", "cci"]
SHORT_LABEL = {"era5": "ERA5-Land SM", "cci": "CCI SM"}
CLIMATE_SERIES = ["precipitation, same month", f"precipitation, {ACCUMULATION_MONTHS} months",
                  "max. temperature, same month"]
PRECIPITATION_SERIES = CLIMATE_SERIES[:2]
REGION_NAMES = ["south", "mediterranean", "north"]
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
OUT_DIR = config.FIGURES_DIR / "climate" / "correlations"
CSV_PATH = config.CLIMATE_PROCESSED / "soil_moisture_vs_eobs_anomaly_correlation_medians.csv"

# ---------------- 1. Monthly anomalies 2011-2024 ----------------
mask = load_mask()
lat = mask["lat"].values
lon = mask["lon"].values

eobs = {}
for var in ["rr", "tx"]:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        eobs[var] = apply_mask(ds[var].astype("float64").load(), mask)
# accumulated: mean of the month and the previous ones (label = last month of the window)
rain_accumulated = eobs["rr"].rolling(time=ACCUMULATION_MONTHS).mean()

climate_anomalies = {
    CLIMATE_SERIES[0]: monthly_anomalies(eobs["rr"]).sel(time=slice(START, None)),
    CLIMATE_SERIES[1]: monthly_anomalies(rain_accumulated).sel(time=slice(START, None)),
    CLIMATE_SERIES[2]: monthly_anomalies(eobs["tx"]).sel(time=slice(START, None)),
}
soil_anomalies = {}
for product in SOIL_MOISTURE_PRODUCTS:
    soil_anomalies[product] = monthly_anomalies(load_cube(product, mask)).sel(time=slice(START, None))
    assert np.array_equal(soil_anomalies[product]["time"].values,
                          climate_anomalies[CLIMATE_SERIES[0]]["time"].values)

# ---------------- 2. Correlation maps ----------------
pearson_maps = {}
spearman_maps = {}
for product in SOIL_MOISTURE_PRODUCTS:
    label = SHORT_LABEL[product]
    pearson_maps[label] = {}
    spearman_maps[label] = {}
    for series in CLIMATE_SERIES:
        pearson, spearman = correlation_maps(soil_anomalies[product], climate_anomalies[series])
        pearson_maps[label][series] = pearson
        spearman_maps[label][series] = spearman

# ---------------- 3. Regional medians ----------------
pixels = mask.values & np.isfinite(pearson_maps[SHORT_LABEL["era5"]][CLIMATE_SERIES[0]])
print(f"pixels with a correlation: {int(pixels.sum())}")
regions = region_masks(lat, lon, pixels, nearest_unit_names(lat, lon, pixels, read_admin_units(MASK_COUNTRIES)))
regions["Iberia"] = pixels
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1

rows = []
print("\nMedian correlation of the monthly anomalies 2011-2024 (Pearson / Spearman)")
for product_label in pearson_maps:
    for series in CLIMATE_SERIES:
        for region in ["Iberia"] + REGION_NAMES:
            for set_name in ["all", "without flagged"]:
                selected = regions[region]
                if set_name == "without flagged":
                    selected = selected & ~flagged
                pearson_median = float(np.median(pearson_maps[product_label][series][selected]))
                spearman_median = float(np.median(spearman_maps[product_label][series][selected]))
                rows.append({"soil_moisture": product_label, "climate_series": series, "region": region,
                             "pixels": set_name, "n_pixels": int(selected.sum()),
                             "pearson_median": round(pearson_median, 3),
                             "spearman_median": round(spearman_median, 3)})
                print(f"  {product_label:24s} {series:30s} {region:14s} {set_name:16s} "
                      f"n={int(selected.sum()):4d}  {pearson_median:+.2f} / {spearman_median:+.2f}")

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
print("\nsaved:", CSV_PATH)

# ---------------- 4. Figures ----------------
for name, maps in [("pearson", pearson_maps), ("spearman", spearman_maps)]:
    print("saved:", plots_soil_moisture_vs_climate.plot_correlation_grid(
        lat, lon, maps,
        f"{name.capitalize()} correlation of the monthly anomalies 2011-2024: soil moisture vs E-OBS",
        str(OUT_DIR / f"soil_moisture_vs_eobs_anomalies_{name}.png"),
        flagged=flagged, flagged_columns=PRECIPITATION_SERIES,
        flagged_label="pixels >= 60 km from every rain gauge in some year 2011-2024"))
