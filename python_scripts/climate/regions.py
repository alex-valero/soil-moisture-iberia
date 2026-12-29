"""
Regions of the analysis grid for the regional trend curves (decided on 10-nov-2026):
  - south         : latitude < 38.5 N, without the pixels of the Mediterranean region
  - mediterranean : Catalonia, Valencian Community and Balearic Islands
  - north         : latitude >= 40 N (Catalonia is in both north and mediterranean)
The latitude limits are those of 04_rock_pca/interpretacion_zanom.py.

Mediterranean region: from the Natural Earth admin_1 units (scale 1:10m; downloaded with
08_climate/01_download/download_admin_regions.py). Each pixel of the mask gets the unit NEAREST to its centre
(distance 0 when the centre is inside it), so that coastal pixels whose centre falls in the sea are not
lost. Candidate units: those of Spain, Portugal, Andorra and Gibraltar (the countries of the mask).
Distances in degrees (enough to find the nearest unit).
"""
import numpy as np
from cartopy.io import shapereader
from shapely.geometry import Point

SOUTH_MAX_LAT = 38.5
NORTH_MIN_LAT = 40.0
MEDITERRANEAN_UNITS = ["Cataluña", "Valenciana", "Islas Baleares"]   # field "region" of Natural Earth
MASK_COUNTRIES = ["Spain", "Portugal", "Andorra", "Gibraltar"]        # field "admin" of Natural Earth


def read_admin_units(countries):
    """Natural Earth admin_1 units of the given countries: list of (region name, geometry)."""
    path = shapereader.natural_earth(resolution="10m", category="cultural", name="admin_1_states_provinces")
    units = []
    for record in shapereader.Reader(path).records():
        if record.attributes["admin"] in countries:
            units.append((record.attributes["region"], record.geometry))
    return units


def nearest_unit_names(lat, lon, mask, units):
    """2D array (lat, lon) of text: region name of the nearest unit for each pixel of the mask ('' outside)."""
    names = np.full((len(lat), len(lon)), "", dtype=object)
    for i in range(len(lat)):
        for j in range(len(lon)):
            if not mask[i, j]:
                continue
            centre = Point(lon[j], lat[i])
            best_distance = None
            best_name = ""
            for name, geometry in units:
                distance = geometry.distance(centre)
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_name = name
            names[i, j] = best_name
    return names


def region_masks(lat, lon, mask, unit_names):
    """
    Dictionary region -> 2D boolean (lat, lon): "south", "mediterranean" and "north", inside `mask`.
    unit_names: output of nearest_unit_names.
    """
    lat_2d = np.repeat(np.asarray(lat)[:, None], len(lon), axis=1)
    mediterranean = np.zeros(mask.shape, dtype=bool)
    for name in MEDITERRANEAN_UNITS:
        mediterranean = mediterranean | (unit_names == name)
    mediterranean = mediterranean & mask
    south = mask & (lat_2d < SOUTH_MAX_LAT) & ~mediterranean
    north = mask & (lat_2d >= NORTH_MIN_LAT)
    return {"south": south, "mediterranean": mediterranean, "north": north}
