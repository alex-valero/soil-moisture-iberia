"""
Maps of the land cover classes at their native resolution, to see which classes there are in the
Iberian Peninsula before deciding how to group them or how to bring them to the 0.25 deg grid.

Maps:
    ESA CCI / C3S Land Cover 2012, 2018, 2022 (300 m, LCCS classes), projection PlateCarree (lat/lon)
    CORINE Land Cover 2012, 2018 (100 m, 44 CLC classes), projection ETRS89-LAEA (EPSG:3035)
Each map is drawn in the projection of its own data, with no resampling: one pixel of the image is one
cell of the map. Official colours of each product. The outline of the 1000-pixel Iberia mask is drawn
on top.

The legend lists the classes present INSIDE the Iberia mask, each with its percentage of the land area
with data inside the mask (rules in land_cover/data.py): sea excluded (CORINE class 523; for CCI, the
cells whose centre falls on CORINE 2018 sea), cells without data excluded, CCI cells weighted by their
area. The same table is printed, with the share of the mask that was excluded as sea or as no data.

Output:
    figures\\land_cover\\01_native_maps\\cci_lc_<year>.png
    figures\\land_cover\\01_native_maps\\corine_<product>.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\plot_native_maps.py
"""
import sys
from pathlib import Path

import cartopy.crs as ccrs

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from land_cover import plots  # noqa: E402
from land_cover.data import (CORINE_NODATA, cci_percentages_in_mask, corine_percentages_in_mask,  # noqa: E402
                             read_cci_map, read_corine_map)

# ---------------- settings ----------------
CCI_YEARS = [2012, 2018, 2022]
CORINE_PRODUCTS = ["clc2012", "clc2018"]
OUT_DIR = config.FIGURES_DIR / "land_cover" / "01_native_maps"
PERCENTAGE_NOTE = "Percentages: share of the land area with data inside the Iberia mask (sea excluded)"

saved = []


def print_summary(summary):
    print(f"  excluded: sea {summary['sea excluded']:.2f} % and no data {summary['no data excluded']:.2f} % "
          f"of the mask area")


# ---------------- 1. CCI LC ----------------
for year in CCI_YEARS:
    classes, lat, lon, legend = read_cci_map(year)
    table, summary = cci_percentages_in_mask(classes, lat, lon)

    print(f"\nCCI LC {year}: {len(table)} classes inside the Iberia mask")
    print_summary(summary)
    percentage_of_code = {}
    for code, percentage in table:
        name, colour = legend[code]
        print(f"  {code:4d}  {name:60s} {percentage:6.2f} %")
        percentage_of_code[code] = percentage
    # legend in code order, which keeps similar classes together
    legend_rows = []
    for code in sorted(percentage_of_code):
        name, colour = legend[code]
        legend_rows.append((f"{code} · {name} ({percentage_of_code[code]:.2f} %)", colour))

    colour_of_value = {}
    for code in legend:
        colour_of_value[code] = legend[code][1]
    rgb = plots.colour_image(classes, colour_of_value)

    # extent of the image = outer edges of the cells (the coordinates are cell centres)
    half_cell = abs(float(lon[1] - lon[0])) / 2
    image_extent = (float(lon.min()) - half_cell, float(lon.max()) + half_cell,
                    float(lat.min()) - half_cell, float(lat.max()) + half_cell)
    title = (f"ESA CCI / C3S Land Cover {year} (300 m, LCCS classes), native resolution\n"
             f"Projection: PlateCarree (lat/lon, WGS84). {PERCENTAGE_NOTE}")
    path = OUT_DIR / f"cci_lc_{year}.png"
    saved.append(plots.plot_class_map(rgb, image_extent, ccrs.PlateCarree(), legend_rows, title, str(path)))

# ---------------- 2. CORINE ----------------
for product in CORINE_PRODUCTS:
    values, bounds, legend = read_corine_map(product)
    table, summary = corine_percentages_in_mask(product)
    year = product[-4:]

    print(f"\nCORINE {year}: {len(table)} classes inside the Iberia mask")
    print_summary(summary)
    percentage_of_index = {}
    for index, percentage in table:
        code, name, colour = legend[index]
        print(f"  {code:4d}  {name:60s} {percentage:6.2f} %")
        percentage_of_index[index] = percentage
    # legend in code order (the index follows the code order)
    legend_rows = []
    for index in sorted(percentage_of_index):
        code, name, colour = legend[index]
        legend_rows.append((f"{code} · {name} ({percentage_of_index[index]:.2f} %)", colour))

    colour_of_value = {}
    for index in legend:
        if index != CORINE_NODATA:
            colour_of_value[index] = legend[index][2]
    # int8 -> uint8 view so the values can index the colour table (-128, outside, becomes 128)
    rgb = plots.colour_image(values.view("uint8"), colour_of_value)
    del values

    left, bottom, right, top = bounds
    title = (f"CORINE Land Cover {year} (100 m, 44 CLC classes, version V2020_20u1), native resolution\n"
             f"Projection: ETRS89-LAEA Europe (EPSG:3035). {PERCENTAGE_NOTE}")
    path = OUT_DIR / f"corine_{product}.png"
    saved.append(plots.plot_class_map(rgb, (left, right, bottom, top), plots.corine_projection(),
                                      legend_rows, title, str(path)))
    del rgb

# ---------------- 3. Checks ----------------
print("\nFigures saved:")
for path in saved:
    print("  ", path)
