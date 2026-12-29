"""
Map of the difference of mean soil moisture, 2014-2024 minus 1991-2013, per pixel, for ERA5-Land and CCI
GAPFILLED (decided on 30-nov-2026).

Why: the linear slope over 1991-2024 is a poor summary of a series that is roughly flat until ~2014 and then
stays below its mean; a difference of means shows that change directly (as Shi et al. 2026, Information
Geography 2, 100044, doi:10.1016/j.infgeo.2026.100044, do with 2000-2023 minus 1993-1999).

Choices (30-nov-2026):
  - Cut in January 2014, chosen by looking at the data: since 2014 the south has had no very wet year
    (E-OBS rain, long-series figures). This must be said when the figure is used.
  - Monthly soil moisture as it is (m3/m3, the monthly 1991-2024 files), mean of all months of each period
    (1991-01 to 2013-12: 276 months; 2014-01 to 2024-12: 132 months, both whole years, so every calendar
    month weighs the same in each period).
  - No significance test. Symmetric colour scale shared by both maps (98th percentile of |difference|).

Output:
    figures\\stl\\03_long_series\\mean_difference_2014-2024_minus_1991-2013.png
    figures\\stl\\03_long_series\\thesis_mean_difference_2014-2024_minus_1991-2013.png   (thesis, no title)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\plot_mean_difference_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools import plots  # noqa: E402
from stl_tools.data import PRODUCTS, apply_mask, load_mask  # noqa: E402

# ---------------- settings ----------------
SOIL_MOISTURE = {   # product: (monthly 1991-2024 file, variable)
    "era5": (config.MONTHLY_DIR / "era5_monthly_1991_2024.nc", "swvl1"),
    "cci": (config.MONTHLY_DIR / "cci_monthly_1991_2024.nc", "sm"),
}
BEFORE = ("1991-01-01", "2013-12-31")
AFTER = ("2014-01-01", "2024-12-31")
OUT_PATH = config.FIGURES_DIR / "stl" / "03_long_series" / "mean_difference_2014-2024_minus_1991-2013.png"
THESIS_PATH = config.FIGURES_DIR / "stl" / "03_long_series" / "thesis_mean_difference_2014-2024_minus_1991-2013.png"

# ---------------- 1. Difference of means per pixel ----------------
mask = load_mask()
differences = {}
for product in SOIL_MOISTURE:
    path, variable = SOIL_MOISTURE[product]
    soil = apply_mask(xr.open_dataset(path)[variable].astype("float64").load(), mask)
    before = soil.sel(time=slice(BEFORE[0], BEFORE[1]))
    after = soil.sel(time=slice(AFTER[0], AFTER[1]))
    if before.sizes["time"] != 276 or after.sizes["time"] != 132:
        raise ValueError(f"{product}: unexpected number of months ({before.sizes['time']}, {after.sizes['time']})")
    difference = after.mean("time") - before.mean("time")
    differences[product] = difference

    # Checks: 1000 pixels, and a short summary
    values = difference.values[mask.values]
    if np.isnan(values).any():
        raise ValueError(f"{product}: NaN inside the mask")
    print(f"{product}: {values.size} pixels; median difference {np.median(values):+.4f} m3/m3; "
          f"{100 * np.mean(values < 0):.0f} % of pixels lower in 2014-2024")

# ---------------- 2. Figure ----------------
all_values = []
for product in differences:
    all_values.append(np.abs(differences[product].values[mask.values]))
limit = float(np.percentile(np.concatenate(all_values), 98))
print(f"colour limit: +-{limit:.4f} m3/m3")

maps = {"2014-2024 minus 1991-2013": {}}   # one row, one column per product
for product in SOIL_MOISTURE:
    maps["2014-2024 minus 1991-2013"][PRODUCTS[product]["label"]] = differences[product]
title = ("Difference of mean soil moisture, 2014-2024 minus 1991-2013\n"
         "(cut chosen by looking at the data: no very wet year in the south since 2014)")
print("saved:", plots.plot_slope_maps(maps, None, limit, None, title, None, str(OUT_PATH), units="m³ m⁻³",
                                      value_name="difference of means"))

# Thesis version: no figure title (the caption replaces it) and only the product above each map
thesis_maps = {"": {}}
for product in SOIL_MOISTURE:
    thesis_maps[""][PRODUCTS[product]["label"]] = differences[product]
print("saved:", plots.plot_slope_maps(thesis_maps, None, limit, None, "", None, str(THESIS_PATH), units="m³ m⁻³",
                                      value_name="difference of means", show_title=False))
