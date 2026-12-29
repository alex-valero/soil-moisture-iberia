"""
Reading of the native land cover maps and of their official legends.

CCI LC (Data/land_cover/cci_lc/cci_lc_<year>.nc):
    variable lccs_class (uint8), codes 0 (no data), 10, 11, ..., 220, on a lat/lon grid of 1/360 deg.
    Latitude is in descending order (north first). The legend (code, name, colour) is stored in the
    attributes flag_values, flag_meanings and flag_colors; flag_colors has no colour for code 0.
CORINE (Data/land_cover/corine/<product>/*.tif):
    int8 raster, 100 m, ETRS89-LAEA (EPSG:3035). Values 1-44 are an INDEX of the 44 CLC classes
    (1 -> 111 'Continuous urban fabric', ..., 44 -> 523 'Sea and ocean'), 48 is NODATA inside the
    CORINE coverage and -128 is outside the coverage (e.g. North Africa). The legend (index, colour,
    code, name) is read from the QGIS colour map of the documentation ZIP that comes with each product.

It also computes the class percentages inside the 1000-pixel Iberia mask (rules further below).
"""
import zipfile

import numpy as np
import xarray as xr

import config

CCI_NO_DATA = 0
CORINE_NODATA = 48
CORINE_OUTSIDE = -128


def cci_map_path(year):
    return config.RAW_CCI_LC_DIR / f"cci_lc_{year}.nc"


def read_cci_map(year):
    """
    Return (classes, lat, lon, legend) of the CCI LC map of one year.
    classes: 2D uint8 array (lat descending); legend: {code: (name, colour '#rrggbb')}.
    """
    with xr.open_dataset(cci_map_path(year)) as ds:
        variable = ds["lccs_class"].isel(time=0)
        classes = variable.values
        lat = ds["lat"].values
        lon = ds["lon"].values
        attributes = variable.attrs

    codes = list(attributes["flag_values"])
    names = attributes["flag_meanings"].split()
    colours = attributes["flag_colors"].split()
    # flag_colors has one colour less than flag_values: code 0 (no data) has none
    if len(colours) != len(codes) - 1 or codes[0] != CCI_NO_DATA:
        raise ValueError("unexpected CCI LC legend attributes")

    legend = {}
    for i in range(1, len(codes)):
        name = names[i].replace("_", " ")
        legend[int(codes[i])] = (name, colours[i - 1])
    return classes, lat, lon, legend


def corine_tif_path(product):
    """The single GeoTIFF of a CORINE product folder ('clc2012', 'clc2018')."""
    tif_files = sorted((config.RAW_CORINE_DIR / product).glob("*.tif"))
    if len(tif_files) != 1:
        raise FileNotFoundError(f"expected one .tif in {config.RAW_CORINE_DIR / product}, found {tif_files}")
    return tif_files[0]


def read_corine_legend(product):
    """
    Return {index: (code, name, colour '#rrggbb')} from the QGIS colour map in the documentation ZIP.
    Each line of that file is: index R G B alpha code - name
    """
    zip_files = sorted((config.RAW_CORINE_DIR / product).glob("*_doc.zip"))
    if len(zip_files) != 1:
        raise FileNotFoundError(f"expected one documentation ZIP in {config.RAW_CORINE_DIR / product}")

    with zipfile.ZipFile(zip_files[0]) as archive:
        legend_file = None
        for name in archive.namelist():
            if name.startswith("Info/Legend/Raster/") and name.endswith("_QGIS.txt"):
                legend_file = name
        if legend_file is None:
            raise FileNotFoundError(f"no QGIS colour map in {zip_files[0]}")
        text = archive.read(legend_file).decode("latin-1")

    legend = {}
    for line in text.splitlines():
        parts = line.split(" ", 6)
        if len(parts) < 7 or not parts[0].isdigit():
            continue   # header lines
        index = int(parts[0])
        red, green, blue = int(parts[1]), int(parts[2]), int(parts[3])
        code_and_name = parts[5] + " " + parts[6]       # e.g. '111 - Continuous urban fabric'
        code, name = code_and_name.split(" - ", 1)
        colour = f"#{red:02x}{green:02x}{blue:02x}"
        legend[index] = (int(code), name.strip(), colour)
    return legend


def read_corine_map(product):
    """
    Return (values, bounds, legend) of a CORINE product.
    values: 2D int8 array (north first); bounds: (left, bottom, right, top) in EPSG:3035 metres;
    legend: as read_corine_legend.
    """
    import rasterio

    with rasterio.open(corine_tif_path(product)) as source:
        values = source.read(1)
        bounds = (source.bounds.left, source.bounds.bottom, source.bounds.right, source.bounds.top)
    return values, bounds, read_corine_legend(product)


# ---------------------------------------------------------------------------------------------
# Class areas per pixel of the Iberia mask (1000 pixels of 0.25 deg)
#
# Rules (decided on 28-oct-2026):
#   - a map cell belongs to a mask pixel if its centre falls in that pixel;
#   - sea is excluded: CORINE class 523 'Sea and ocean'; for CCI, which has a single class 210
#     'water' for sea and inland water, a CCI cell is sea if its centre falls on a CORINE 2018
#     sea cell (whatever its CCI class); inland water stays as a class;
#   - cells without data are excluded (CCI code 0; CORINE 48 NODATA and -128 outside the coverage,
#     e.g. Andorra) and their share is reported;
#   - CCI cells (1/360 deg) are weighted by their area (cos of the latitude), so the result is a
#     share of surface, as for CORINE, whose 100 m cells are all equal.
# The per-pixel areas are the base of both the class fractions of each pixel (fractions.py) and
# the class percentages of the whole mask (used in the legends of the native maps).
# ---------------------------------------------------------------------------------------------
CORINE_SEA_INDEX = 44          # index of class 523 'Sea and ocean' in the CORINE raster
SEA_REFERENCE_PRODUCT = "clc2018"
MASK_CELL_DEGREES = 0.25
CORINE_BLOCK_ROWS = 500        # CORINE is processed in blocks of rows to limit memory


def read_iberia_mask():
    """Return (mask as 2D bool array, lat, lon) of the 0.25 deg Iberia mask (lat descending)."""
    with xr.open_dataset(config.IBERIA_MASK) as ds:
        mask = (ds["iberia_mask"] == 1).values
        lat = ds["lat"].values.astype(float)
        lon = ds["lon"].values.astype(float)
    if not lat[0] > lat[-1]:
        raise ValueError("the mask latitude is expected in descending order")
    return mask, lat, lon


def mask_pixel_of_points(lat_points, lon_points, mask, lat, lon):
    """
    For each point (lat, lon), the flat index (row * n_columns + column) of the mask pixel it falls
    in, or -1 if it is not inside one of the mask pixels. lat must be descending, as in the mask.
    """
    north_edge = lat.max() + MASK_CELL_DEGREES / 2
    west_edge = lon.min() - MASK_CELL_DEGREES / 2
    rows = np.floor((north_edge - lat_points) / MASK_CELL_DEGREES).astype(int)
    columns = np.floor((lon_points - west_edge) / MASK_CELL_DEGREES).astype(int)
    inside_grid = (rows >= 0) & (rows < mask.shape[0]) & (columns >= 0) & (columns < mask.shape[1])

    pixel = np.full(lat_points.shape, -1, dtype=np.int64)
    flat_index = rows[inside_grid] * mask.shape[1] + columns[inside_grid]
    in_mask = mask[rows[inside_grid], columns[inside_grid]]
    pixel[inside_grid] = np.where(in_mask, flat_index, -1)
    return pixel


def corine_sea_at_points(lat_points, lon_points):
    """Boolean array: True where the point falls on a CORINE 2018 'Sea and ocean' cell."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(corine_tif_path(SEA_REFERENCE_PRODUCT)) as source:
        values = source.read(1)
        left, top = source.bounds.left, source.bounds.top
        cell = source.res[0]
        to_corine = Transformer.from_crs("EPSG:4326", source.crs, always_xy=True)

    x, y = to_corine.transform(lon_points, lat_points)
    rows = np.floor((top - y) / cell).astype(int)
    columns = np.floor((x - left) / cell).astype(int)
    inside_raster = (rows >= 0) & (rows < values.shape[0]) & (columns >= 0) & (columns < values.shape[1])
    sea = np.zeros(lat_points.shape, dtype=bool)
    sea[inside_raster] = values[rows[inside_raster], columns[inside_raster]] == CORINE_SEA_INDEX
    return sea


def cci_areas_by_pixel(classes, lat, lon):
    """
    Areas inside each mask pixel of one CCI map (relative units: a 1/360 deg cell at the equator = 1).
    Returns (class_area, sea_area, no_data_area):
        class_area:   (n_mask_rows * n_mask_columns, 256), area of each class value in each pixel,
                      sea and no data excluded
        sea_area:     (n_mask_rows * n_mask_columns,), area excluded as sea
        no_data_area: (n_mask_rows * n_mask_columns,), area excluded as no data (and not sea)
    Pixels outside the mask are all zero.
    """
    mask, mask_lat, mask_lon = read_iberia_mask()
    n_pixels = mask.size

    lat_points, lon_points = np.meshgrid(lat, lon, indexing="ij")
    pixel = mask_pixel_of_points(lat_points, lon_points, mask, mask_lat, mask_lon)
    in_mask = pixel >= 0

    cell_pixel = pixel[in_mask]
    cell_lat = lat_points[in_mask]
    cell_lon = lon_points[in_mask]
    cell_class = classes[in_mask].astype(np.int64)
    cell_area = np.cos(np.radians(cell_lat))   # relative area of a 1/360 deg cell

    sea = corine_sea_at_points(cell_lat, cell_lon)
    no_data = (cell_class == CCI_NO_DATA) & ~sea
    counted = ~sea & ~no_data

    combined = cell_pixel[counted] * 256 + cell_class[counted]
    class_area = np.bincount(combined, weights=cell_area[counted], minlength=n_pixels * 256)
    class_area = class_area.reshape(n_pixels, 256)
    sea_area = np.bincount(cell_pixel[sea], weights=cell_area[sea], minlength=n_pixels)
    no_data_area = np.bincount(cell_pixel[no_data], weights=cell_area[no_data], minlength=n_pixels)
    return class_area, sea_area, no_data_area


def corine_areas_by_pixel(product):
    """
    Areas (number of 100 m cells) inside each mask pixel of one CORINE map, indexed by the raster
    value (index 1-44, not the CLC code). Same outputs as cci_areas_by_pixel.
    The raster is processed in blocks of CORINE_BLOCK_ROWS rows, because converting the 150 million
    cell centres to lat/lon at once would need several GB of memory.
    """
    import rasterio
    from pyproj import Transformer

    mask, mask_lat, mask_lon = read_iberia_mask()
    n_pixels = mask.size
    with rasterio.open(corine_tif_path(product)) as source:
        values = source.read(1)
        left, top = source.bounds.left, source.bounds.top
        cell = source.res[0]
        to_lat_lon = Transformer.from_crs(source.crs, "EPSG:4326", always_xy=True)

    n_rows, n_columns = values.shape
    x_centres = left + (np.arange(n_columns) + 0.5) * cell
    class_area = np.zeros(n_pixels * 256)
    sea_area = np.zeros(n_pixels)
    no_data_area = np.zeros(n_pixels)

    for first_row in range(0, n_rows, CORINE_BLOCK_ROWS):
        last_row = min(first_row + CORINE_BLOCK_ROWS, n_rows)
        y_centres = top - (np.arange(first_row, last_row) + 0.5) * cell
        x_points, y_points = np.meshgrid(x_centres, y_centres)
        lon_points, lat_points = to_lat_lon.transform(x_points, y_points)
        pixel = mask_pixel_of_points(lat_points, lon_points, mask, mask_lat, mask_lon)
        in_mask = pixel >= 0

        cell_pixel = pixel[in_mask]
        cell_value = values[first_row:last_row][in_mask]
        sea = cell_value == CORINE_SEA_INDEX
        no_data = (cell_value == CORINE_NODATA) | (cell_value == CORINE_OUTSIDE)
        counted = ~sea & ~no_data

        # int8 -> uint8 view so the values can be used as indices (all counted values are 1-43)
        combined = cell_pixel[counted] * 256 + cell_value[counted].view(np.uint8).astype(np.int64)
        class_area += np.bincount(combined, minlength=n_pixels * 256)
        sea_area += np.bincount(cell_pixel[sea], minlength=n_pixels)
        no_data_area += np.bincount(cell_pixel[no_data], minlength=n_pixels)

    return class_area.reshape(n_pixels, 256), sea_area, no_data_area


# ---------------------------------------------------------------------------------------------
# Class percentages of the whole mask (legends of the native maps)
# ---------------------------------------------------------------------------------------------
def percentage_table(area_by_value):
    """
    area_by_value: array of 256 totals (area or number of cells) per class value.
    Returns [(value, percentage)] of the classes present, largest first.
    """
    total = area_by_value.sum()
    order = np.argsort(area_by_value)[::-1]
    table = []
    for value in order:
        if area_by_value[value] > 0:
            table.append((int(value), 100.0 * area_by_value[value] / total))
    return table


def mask_percentages(class_area, sea_area, no_data_area):
    """
    Class percentages of the whole mask from the per-pixel areas.
    Returns (table [(value, %)], summary dict with the excluded shares in % of the mask area).
    """
    area_by_value = class_area.sum(axis=0)
    mask_area = area_by_value.sum() + sea_area.sum() + no_data_area.sum()
    summary = {
        "sea excluded": 100.0 * sea_area.sum() / mask_area,
        "no data excluded": 100.0 * no_data_area.sum() / mask_area,
    }
    return percentage_table(area_by_value), summary


def cci_percentages_in_mask(classes, lat, lon):
    """Class percentages of a CCI map inside the Iberia mask: (table [(code, %)], summary)."""
    class_area, sea_area, no_data_area = cci_areas_by_pixel(classes, lat, lon)
    return mask_percentages(class_area, sea_area, no_data_area)


def corine_percentages_in_mask(product):
    """Class percentages of a CORINE map inside the Iberia mask: (table [(raster index, %)], summary)."""
    class_area, sea_area, no_data_area = corine_areas_by_pixel(product)
    return mask_percentages(class_area, sea_area, no_data_area)

