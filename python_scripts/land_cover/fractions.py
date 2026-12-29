"""
Fraction of each land cover class and group inside each pixel of the 0.25 deg Iberia mask.

Fraction = share of the LAND area WITH DATA of the pixel (rules in data.py: sea and no data excluded,
CCI weighted by cell area). The class fractions of a pixel add up to 1; the group fractions are sums
of class fractions, so they also add up to 1. The share of the pixel excluded as sea or as no data is
kept apart (sea_fraction, no_data_fraction, as a share of all the mapped area of the pixel).

The class fractions are saved as well as the group fractions, so a class can be moved to another
group later without recomputing anything.

Groups (each product has its own grouping; the groups are not equivalent between products):
  - CORINE: the official level 2 of the CLC nomenclature (15 classes, the first two digits of the
    code), with their official names (decided on 29-oct-2026: use the
    hierarchy of the dataset instead of our own groups). Class 523 (sea) is excluded.
  - CCI: our 9 groups of 28-oct-2026. Each group is a set of whole level-1 classes with their
    regional subclasses (no official class is split), but several groups join level-1 classes
    (e.g. all the forests), which is our own choice.
Codes listed in a group but absent from Iberia have no effect.
"""
import numpy as np
import xarray as xr

import config

CORINE_GROUPS = [
    ("11 Urban fabric", [111, 112]),
    ("12 Industrial, commercial and transport units", [121, 122, 123, 124]),
    ("13 Mine, dump and construction sites", [131, 132, 133]),
    ("14 Artificial, non-agricultural vegetated areas", [141, 142]),
    ("21 Arable land", [211, 212, 213]),
    ("22 Permanent crops", [221, 222, 223]),
    ("23 Pastures", [231]),
    ("24 Heterogeneous agricultural areas", [241, 242, 243, 244]),
    ("31 Forests", [311, 312, 313]),
    ("32 Scrub and/or herbaceous vegetation associations", [321, 322, 323, 324]),
    ("33 Open spaces with little or no vegetation", [331, 332, 333, 334, 335]),
    ("41 Inland wetlands", [411, 412]),
    ("42 Maritime wetlands", [421, 422, 423]),
    ("51 Inland waters", [511, 512]),
    ("52 Marine waters", [521, 522]),
]

CCI_GROUPS = [
    ("Rainfed cropland", [10, 11, 12]),
    ("Irrigated cropland", [20]),
    ("Cropland-natural mosaics", [30, 40]),
    ("Forest", [50, 60, 61, 62, 70, 71, 72, 80, 81, 82, 90]),
    ("Shrubland and tree-shrub mosaic", [100, 120, 121, 122]),
    ("Herbaceous and grassland", [110, 130]),
    ("Sparse vegetation and bare", [140, 150, 151, 152, 153, 200, 201, 202]),
    ("Urban", [190]),
    ("Water and wetlands", [160, 170, 180, 210, 220]),
]

FRACTIONS_DIR = config.PROCESSED / "land_cover"
CCI_FRACTIONS_FILE = FRACTIONS_DIR / "cci_lc_fractions_2010_2022.nc"
CORINE_FRACTIONS_FILE = FRACTIONS_DIR / "corine_fractions_2012_2018.nc"


def pixel_fractions(class_area, sea_area, no_data_area, values, n_rows, n_columns):
    """
    Turn the per-pixel areas of data.py into fractions on the mask grid.
    values: the class values (columns of class_area) to keep, in order.
    Returns (class_fraction (n_values, n_rows, n_columns), sea_fraction, no_data_fraction):
        class fractions over the land area with data of the pixel (NaN where the pixel has none,
        e.g. outside the mask); sea and no-data fractions over all the mapped area of the pixel.
    """
    land_area = class_area.sum(axis=1)
    mapped_area = land_area + sea_area + no_data_area

    class_fraction = np.full((len(values), n_rows * n_columns), np.nan)
    has_land = land_area > 0
    for i in range(len(values)):
        class_fraction[i, has_land] = class_area[has_land, values[i]] / land_area[has_land]

    sea_fraction = np.full(n_rows * n_columns, np.nan)
    no_data_fraction = np.full(n_rows * n_columns, np.nan)
    is_mapped = mapped_area > 0
    sea_fraction[is_mapped] = sea_area[is_mapped] / mapped_area[is_mapped]
    no_data_fraction[is_mapped] = no_data_area[is_mapped] / mapped_area[is_mapped]

    return (class_fraction.reshape(len(values), n_rows, n_columns),
            sea_fraction.reshape(n_rows, n_columns),
            no_data_fraction.reshape(n_rows, n_columns))


def group_fractions(class_fraction, class_codes, groups):
    """
    Sum the class fractions of each group, for one map.
    class_fraction: (n_classes, n_rows, n_columns), classes in the order of class_codes.
    Raises an error if a class with a fraction above 0 is in no group, or if a class is in more
    than one group, so no area is lost or counted twice.
    Returns (n_groups, n_rows, n_columns); NaN where the pixel has no land data.
    """
    group_of_code = {}
    for g in range(len(groups)):
        for code in groups[g][1]:
            if code in group_of_code:
                raise ValueError(f"class {code} is in more than one group")
            group_of_code[code] = g

    result = np.zeros((len(groups), class_fraction.shape[1], class_fraction.shape[2]))
    no_land = np.isnan(class_fraction[0])
    for i in range(len(class_codes)):
        code = class_codes[i]
        if code not in group_of_code:
            if np.nansum(class_fraction[i]) > 0:
                raise ValueError(f"class {code} is present but is in no group")
            continue
        result[group_of_code[code]] += np.nan_to_num(class_fraction[i])
    result[:, no_land] = np.nan
    return result


def dominant_group(group_fraction):
    """
    Index of the group with the largest fraction in each pixel (NaN where the pixel has no data) and
    that largest fraction. group_fraction: (n_groups, n_lat, n_lon).
    """
    has_data = ~np.isnan(group_fraction[0])
    filled = np.nan_to_num(group_fraction, nan=-1.0)
    dominant_index = np.argmax(filled, axis=0).astype(float)
    dominant_fraction = np.max(filled, axis=0)
    dominant_index[~has_data] = np.nan
    dominant_fraction[~has_data] = np.nan
    return dominant_index, dominant_fraction


def fractions_dataset(years, class_codes, class_names, groups, class_fraction, sea_fraction,
                      no_data_fraction, lat, lon, product_description):
    """
    Build the NetCDF dataset of one product.
    class_fraction: (year, class, lat, lon); sea_fraction and no_data_fraction: (year, lat, lon).
    """
    group_names = []
    group_members = []
    for name, codes in groups:
        group_names.append(name)
        code_text = []
        for code in codes:
            code_text.append(str(code))
        group_members.append(" ".join(code_text))

    group_fraction = np.zeros((len(years), len(groups), len(lat), len(lon)))
    for i in range(len(years)):
        group_fraction[i] = group_fractions(class_fraction[i], class_codes, groups)

    ds = xr.Dataset(
        {
            "class_fraction": (("year", "class_code", "lat", "lon"), class_fraction.astype("float32")),
            "group_fraction": (("year", "group", "lat", "lon"), group_fraction.astype("float32")),
            "sea_fraction": (("year", "lat", "lon"), sea_fraction.astype("float32")),
            "no_data_fraction": (("year", "lat", "lon"), no_data_fraction.astype("float32")),
        },
        coords={
            "year": years,
            "class_code": class_codes,
            "class_name": ("class_code", class_names),
            "group": group_names,
            "group_classes": ("group", group_members),
            "lat": lat,
            "lon": lon,
        },
    )
    ds["class_fraction"].attrs["description"] = (
        "fraction of the land area with data of the pixel occupied by the class (sea and no data excluded)")
    ds["group_fraction"].attrs["description"] = "sum of the class fractions of the group (codes in group_classes)"
    ds["sea_fraction"].attrs["description"] = "fraction of the mapped area of the pixel excluded as sea"
    ds["no_data_fraction"].attrs["description"] = "fraction of the mapped area of the pixel excluded as no data"
    ds.attrs["product"] = product_description
    ds.attrs["grid"] = "0.25 deg Iberia mask (1000 pixels); NaN outside the mask"
    ds.attrs["rules"] = (
        "a map cell belongs to a pixel if its centre falls in it; sea excluded (CORINE 523; for CCI, "
        "cells whose centre falls on CORINE 2018 sea); no data excluded (CCI 0; CORINE 48 and -128); "
        "CCI cells weighted by cos(latitude)")
    return ds


def verify_fractions(ds, n_mask_pixels):
    """
    Checks before saving: fractions in [0, 1]; class and group fractions add up to 1 in every pixel
    with land data; number of pixels with data. Returns a list of text lines for the report.
    """
    report = []
    for name in ["class_fraction", "group_fraction", "sea_fraction", "no_data_fraction"]:
        values = ds[name].values
        if np.nanmin(values) < -1e-6 or np.nanmax(values) > 1 + 1e-6:
            raise ValueError(f"{name} outside [0, 1]")

    class_sum = ds["class_fraction"].sum("class_code", min_count=1).values
    group_sum = ds["group_fraction"].sum("group", min_count=1).values
    has_data = ~np.isnan(ds["class_fraction"].isel(class_code=0).values)
    if np.nanmax(np.abs(class_sum[has_data] - 1)) > 1e-5:
        raise ValueError("class fractions do not add up to 1")
    if np.nanmax(np.abs(group_sum[has_data] - 1)) > 1e-5:
        raise ValueError("group fractions do not add up to 1")

    for i in range(ds.sizes["year"]):
        n_with_data = int(has_data[i].sum())
        report.append(f"{int(ds['year'][i])}: {n_with_data} of {n_mask_pixels} mask pixels with land data")
    report.append("class and group fractions add up to 1 in every pixel with data; all fractions in [0, 1]")
    return report


def save_fractions(ds, path):
    """Save with zlib compression (complevel 4), creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {}
    for name in ds.data_vars:
        encoding[name] = {"zlib": True, "complevel": 4}
    ds.to_netcdf(path, encoding=encoding)
    return path
