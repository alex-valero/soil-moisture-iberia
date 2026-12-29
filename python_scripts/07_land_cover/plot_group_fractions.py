"""
Step B of the land cover analysis: how mixed are the 0.25 deg pixels? Figures of the group
fractions computed by compute_fractions.py, to decide later whether to work with the fractions or
with the dominant group of each pixel (and with which threshold).

For each product (CCI LC and CORINE, year YEAR):
    - one map per group with its fraction in each pixel;
    - the dominant group of each pixel and its fraction;
and one figure with the histogram of the fraction of the dominant group, both products.
It prints, for each product, how many pixels each group dominates and how many pixels have a
dominant group above several fractions (only to describe how mixed they are; no threshold is chosen
here).

Input:  Data\\SM\\processed\\land_cover\\{cci_lc_fractions_2010_2022, corine_fractions_2012_2018}.nc
Output: figures\\land_cover\\02_group_fractions\\
            group_fractions_<product>_<year>.png
            dominant_group_<product>_<year>.png
            dominant_fraction_histogram_<year>.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\plot_group_fractions.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from land_cover import plots  # noqa: E402
from land_cover.fractions import CCI_FRACTIONS_FILE, CORINE_FRACTIONS_FILE, dominant_group  # noqa: E402

# ---------------- settings ----------------
YEAR = 2018   # common to both products
PRODUCTS = [
    ("cci_lc", "ESA CCI / C3S Land Cover", CCI_FRACTIONS_FILE),
    ("corine", "CORINE Land Cover", CORINE_FRACTIONS_FILE),
]
DOMINANT_LEVELS = [30, 40, 50, 60, 70, 80, 90]   # only to describe the histogram, not a threshold
OUT_DIR = config.FIGURES_DIR / "land_cover" / "02_group_fractions"

saved = []
dominant_fractions_of_product = {}

for short_name, long_name, path in PRODUCTS:
    with xr.open_dataset(path) as ds:
        one_year = ds.sel(year=YEAR).load()
    group_fraction = one_year["group_fraction"].values
    group_names = []
    for name in one_year["group"].values:
        group_names.append(str(name))
    lat = one_year["lat"].values
    lon = one_year["lon"].values

    # ---------------- 1. Maps ----------------
    title = f"{long_name} {YEAR}: fraction of each group in each 0.25° pixel"
    saved.append(plots.plot_group_fraction_maps(group_fraction, group_names, lat, lon, title,
                                                str(OUT_DIR / f"group_fractions_{short_name}_{YEAR}.png")))
    title = f"{long_name} {YEAR}: dominant group of each 0.25° pixel"
    saved.append(plots.plot_dominant_group(group_fraction, group_names, lat, lon, title,
                                           str(OUT_DIR / f"dominant_group_{short_name}_{YEAR}.png")))

    # ---------------- 2. How mixed the pixels are ----------------
    dominant_index, dominant_fraction = dominant_group(group_fraction)
    has_data = ~np.isnan(dominant_fraction)
    dominant_fractions_of_product[f"{long_name} {YEAR}"] = dominant_fraction[has_data]
    n_pixels = int(has_data.sum())

    print(f"\n{long_name} {YEAR} ({n_pixels} pixels)")
    print("  pixels where each group is the dominant one (median fraction of the dominant group):")
    for g in range(len(group_names)):
        is_dominant = dominant_index == g
        n_dominant = int(is_dominant.sum())
        if n_dominant > 0:
            median_text = f"{100 * np.median(dominant_fraction[is_dominant]):5.1f} %"
        else:
            median_text = "    -"
        print(f"    {group_names[g]:35s} {n_dominant:5d}   {median_text}")
    print("  pixels whose dominant group occupies at least:")
    for level in DOMINANT_LEVELS:
        n_above = int(np.sum(dominant_fraction[has_data] >= level / 100))
        print(f"    {level:3d} %: {n_above:5d} pixels ({100 * n_above / n_pixels:5.1f} %)")

# ---------------- 3. Histogram ----------------
title = f"How mixed are the 0.25° pixels? Fraction of the dominant group ({YEAR})"
saved.append(plots.plot_dominant_fraction_histograms(dominant_fractions_of_product, title,
                                                     str(OUT_DIR / f"dominant_fraction_histogram_{YEAR}.png")))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
