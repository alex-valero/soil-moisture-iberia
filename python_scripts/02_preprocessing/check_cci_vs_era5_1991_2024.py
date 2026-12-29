"""
Homogeneity check of the long series (1991-2024): CCI GAPFILLED against ERA5-Land, by region (decided on 18-nov-2026).

Why: in 1991-2024 CCI shows the south lowest in 2016-2024 while ERA5-Land does not, and CCI barely moves
before ~2003. CCI merges many satellites that enter and leave over time; ESA CCI corrects the breaks
(Preimesberger et al. 2021, doi:10.1109/TGRS.2020.3012896; PUG v09.2, section 2, step 6), but some may
remain. ERA5-Land is a model and is not a truth either; the point is the SHAPE of the difference:
  - steps at the dates of satellite changes -> probably the product;
  - a slow separation -> could be real, or a process ERA5-Land does not have, or a model drift.

Choices:
  - Regions south, Mediterranean and north (climate/regions.py), the same pixels for both products (the
    Ward clusters are different in each product).
  - Standardized anomalies per pixel, as zanom (calendar-month mean of 1991-2024 removed, divided by one
    standard deviation per pixel), so that the different scale of the products does not matter; then the
    simple mean of the region.
  - Yearly means: calendar years.
  - Vertical lines: APPROXIMATE dates of the main satellite changes, from memory, NOT verified (the PUG
    v09.2 Figure 1 shows the sensors but its time axis could not be read).

Output:
    figures\\stl\\03_long_series\\cci_vs_era5_standardized_anomalies_1991_2024.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\check_cci_vs_era5_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from climate.regions import MASK_COUNTRIES, nearest_unit_names, read_admin_units, region_masks  # noqa: E402
from preprocessing.homogeneity import plot_product_difference, standardized_anomalies  # noqa: E402
from stl_tools.data import load_mask  # noqa: E402

# ---------------- settings ----------------
REGION_NAMES = ["south", "mediterranean", "north"]
# Approximate (from memory, not verified) start or end of the main sensors in the merged record
SENSOR_DATES = {
    "AMSR-E starts (approx.)": "2002-07",
    "ASCAT-A starts (approx.)": "2007-01",
    "SMOS starts (approx.)": "2010-01",
    "AMSR-E ends (approx.)": "2011-10",
    "AMSR2 starts (approx.)": "2012-07",
    "SMAP starts (approx.)": "2015-04",
}
OUT_PATH = config.FIGURES_DIR / "stl" / "03_long_series" / "cci_vs_era5_standardized_anomalies_1991_2024.png"

# ---------------- 1. Read both products, 1991-2024, mask pixels ----------------
mask = load_mask()
pixels = mask.values
cci = xr.open_dataset(config.MONTHLY_DIR / "cci_monthly_1991_2024.nc")
era5 = xr.open_dataset(config.MONTHLY_DIR / "era5_monthly_1991_2024.nc")
times = pd.DatetimeIndex(cci["time"].values)
if not (pd.DatetimeIndex(era5["time"].values) == times).all():
    raise ValueError("the two products do not have the same months")
months = times.month.values
cci_values = cci["sm"].values.astype("float64")[:, pixels]
era5_values = era5["swvl1"].values.astype("float64")[:, pixels]
observed = cci["gapmask"].values.astype("float64")[:, pixels]

# ---------------- 2. Standardized anomalies and regional means ----------------
cci_anomalies = standardized_anomalies(cci_values, months)
era5_anomalies = standardized_anomalies(era5_values, months)
lat = mask["lat"].values
lon = mask["lon"].values
regions = region_masks(lat, lon, pixels, nearest_unit_names(lat, lon, pixels, read_admin_units(MASK_COUNTRIES)))

rows = []
for name in REGION_NAMES:
    in_region = regions[name][pixels]
    row = {"label": name, "first": np.nanmean(cci_anomalies[:, in_region], axis=1),
           "second": np.nanmean(era5_anomalies[:, in_region], axis=1),
           "first_label": "CCI", "second_label": "ERA5-Land",
           "observed": np.nanmean(observed[:, in_region], axis=1)}
    rows.append(row)
    correlation = np.corrcoef(row["first"], row["second"])[0, 1]
    print(f"{name}: {int(in_region.sum())} pixels; monthly correlation CCI vs ERA5-Land {correlation:.2f}")

title = ("Homogeneity check: CCI GAPFILLED vs ERA5-Land, regional mean of the standardized anomalies "
         "(1991-2024)\nRed dotted lines: APPROXIMATE dates of satellite changes, from memory, not verified")
print("saved:", plot_product_difference(times, rows, SENSOR_DATES, title, str(OUT_PATH)))
