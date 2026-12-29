"""
Step A of the land cover analysis: fraction of each class and of each group inside each pixel of
the 0.25 deg Iberia mask (1000 pixels), for ESA CCI / C3S LC (every year 2010-2022) and CORINE
(2012 and 2018).

Fraction = share of the land area with data of the pixel: sea and no data excluded, CCI cells
weighted by their area (rules in land_cover/data.py). The groups are those of land_cover/fractions.py.
Both the class fractions and the group fractions are saved, plus the share of each pixel excluded as
sea and as no data.

Output:
    Data\\SM\\processed\\land_cover\\cci_lc_fractions_2010_2022.nc
    Data\\SM\\processed\\land_cover\\corine_fractions_2012_2018.nc
It prints the checks (fractions add up to 1, range, pixels with data) and the files saved.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\compute_fractions.py
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from land_cover.data import (cci_areas_by_pixel, corine_areas_by_pixel, read_cci_map,  # noqa: E402
                             read_corine_legend, read_iberia_mask)
from land_cover.fractions import (CCI_FRACTIONS_FILE, CCI_GROUPS, CORINE_FRACTIONS_FILE,  # noqa: E402
                                  CORINE_GROUPS, fractions_dataset, pixel_fractions, save_fractions,
                                  verify_fractions)

# ---------------- settings ----------------
CCI_YEARS = list(range(2010, 2023))
CORINE_PRODUCTS = ["clc2012", "clc2018"]
CORINE_SEA_CODE = 523   # excluded, so it is not a class of the output

mask, lat, lon = read_iberia_mask()
n_rows, n_columns = mask.shape
n_mask_pixels = int(mask.sum())

# ---------------- 1. CCI LC, every year ----------------
class_fractions = []
sea_fractions = []
no_data_fractions = []
for year in CCI_YEARS:
    classes, map_lat, map_lon, legend = read_cci_map(year)
    if year == CCI_YEARS[0]:
        cci_codes = sorted(legend)          # every class of the legend (code 0, no data, is not one)
        cci_names = []
        for code in cci_codes:
            cci_names.append(legend[code][0])
    class_area, sea_area, no_data_area = cci_areas_by_pixel(classes, map_lat, map_lon)
    class_fraction, sea_fraction, no_data_fraction = pixel_fractions(
        class_area, sea_area, no_data_area, cci_codes, n_rows, n_columns)
    class_fractions.append(class_fraction)
    sea_fractions.append(sea_fraction)
    no_data_fractions.append(no_data_fraction)
    print(f"CCI LC {year}: done")

cci = fractions_dataset(CCI_YEARS, cci_codes, cci_names, CCI_GROUPS, np.array(class_fractions),
                        np.array(sea_fractions), np.array(no_data_fractions), lat, lon,
                        "ESA CCI / C3S Land Cover v2.0.7cds (2010-2015) and v2.1.1 (2016-2022), 300 m")
print("\nChecks CCI LC:")
for line in verify_fractions(cci, n_mask_pixels):
    print("  ", line)

# ---------------- 2. CORINE, 2012 and 2018 ----------------
class_fractions = []
sea_fractions = []
no_data_fractions = []
corine_years = []
for product in CORINE_PRODUCTS:
    legend = read_corine_legend(product)
    # class axis: CLC codes; the raster stores an index, so keep the index of each code
    corine_indices = []
    corine_codes = []
    corine_names = []
    for index in sorted(legend):
        code, name, colour = legend[index]
        if code == CORINE_SEA_CODE or index == 48:   # sea (excluded) and the NODATA entry
            continue
        corine_indices.append(index)
        corine_codes.append(code)
        corine_names.append(name)

    class_area, sea_area, no_data_area = corine_areas_by_pixel(product)
    class_fraction, sea_fraction, no_data_fraction = pixel_fractions(
        class_area, sea_area, no_data_area, corine_indices, n_rows, n_columns)
    class_fractions.append(class_fraction)
    sea_fractions.append(sea_fraction)
    no_data_fractions.append(no_data_fraction)
    corine_years.append(int(product[-4:]))
    print(f"CORINE {product}: done")

corine = fractions_dataset(corine_years, corine_codes, corine_names, CORINE_GROUPS, np.array(class_fractions),
                           np.array(sea_fractions), np.array(no_data_fractions), lat, lon,
                           "CORINE Land Cover V2020_20u1, 100 m (CLC 2012 revised in the 2018 campaign, CLC 2018)")
print("\nChecks CORINE:")
for line in verify_fractions(corine, n_mask_pixels):
    print("  ", line)

# ---------------- 3. Save ----------------
print("\nSaved:")
print("  ", save_fractions(cci, CCI_FRACTIONS_FILE))
print("  ", save_fractions(corine, CORINE_FRACTIONS_FILE))
