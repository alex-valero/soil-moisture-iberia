"""
Selection of the reference pixels for the STL exploration.

Pixels are chosen by criteria DECLARED BEFORE looking at the results (geographic region or fraction
of CCI observations), never by how their soil moisture behaves, so the exploration cannot be "tuned"
towards a desired result.

Each pixel is a plain dictionary:
    {"name": "North (northern plateau)", "ilat": 7, "ilon": 19, "lat": 42.125, "lon": -4.625}
where ilat/ilon are its row/column in the grid and lat/lon the coordinates of its centre.
"""
import unicodedata

import numpy as np


def make_pixel(name, mask, ilat, ilon):
    """Dictionary describing the pixel at row ilat, column ilon of the grid of `mask`."""
    pixel = {
        "name": name,
        "ilat": int(ilat),
        "ilon": int(ilon),
        "lat": float(mask["lat"].values[ilat]),
        "lon": float(mask["lon"].values[ilon]),
    }
    return pixel


def describe_pixel(pixel):
    """Text for figure titles, e.g. 'Centre (La Mancha) (39.625°N, -3.625°E)'."""
    return f"{pixel['name']} ({pixel['lat']:.3f}°N, {pixel['lon']:.3f}°E)"


def file_safe_name(name):
    """
    Short name for files: no accents, no spaces and without the explanatory parenthesis.
    'North (northern plateau)' -> 'north'; 'No CCI observations' -> 'no_cci_observations'.
    """
    short_name = name.split(" (")[0]
    ascii_name = unicodedata.normalize("NFKD", short_name).encode("ascii", "ignore").decode()
    words = ascii_name.lower().split()
    return "_".join(words)


def nearest_valid_pixel(mask, lat, lon, name):
    """
    Pixel of the mask closest to the point (lat, lon). The distance is measured in degrees, with the
    longitude difference multiplied by cos(lat) (a degree of longitude is shorter than one of latitude).
    """
    grid_lat, grid_lon = np.meshgrid(mask["lat"].values, mask["lon"].values, indexing="ij")
    distance2 = (grid_lat - lat) ** 2 + (np.cos(np.deg2rad(lat)) * (grid_lon - lon)) ** 2
    distance2 = np.where(mask.values, distance2, np.inf)   # pixels outside the mask cannot be chosen
    if not np.isfinite(distance2).any():
        raise ValueError("the mask has no valid pixels")
    ilat, ilon = np.unravel_index(np.argmin(distance2), distance2.shape)
    return make_pixel(name, mask, ilat, ilon)


def mean_observed_fraction(gapmask, first_year, last_year):
    """(lat, lon) map of the mean fraction of real CCI observations between two years (both included)."""
    period = gapmask.sel(time=slice(f"{first_year}-01-01", f"{last_year}-12-31"))
    return period.mean("time").values


def pixel_lowest_observed(gapmask, mask, years, name):
    """Pixel of the mask with the LOWEST mean fraction of real CCI observations in years = (first, last)."""
    observed = mean_observed_fraction(gapmask, years[0], years[1])
    observed = np.where(mask.values, observed, np.inf)
    ilat, ilon = np.unravel_index(np.argmin(observed), observed.shape)
    return make_pixel(name, mask, ilat, ilon)


def pixel_largest_drop(gapmask, mask, low_years, ref_years, name, min_ref_obs=0.5):
    """
    Pixel that LOSES the most real CCI observations in low_years compared with ref_years
    (observed fraction in ref_years minus that in low_years). Only pixels well observed in ref_years
    (fraction > min_ref_obs) are considered, so as not to pick one that never had data.
    """
    ref = mean_observed_fraction(gapmask, ref_years[0], ref_years[1])
    low = mean_observed_fraction(gapmask, low_years[0], low_years[1])
    can_be_chosen = mask.values & (ref > min_ref_obs)
    drop = np.where(can_be_chosen, ref - low, -np.inf)
    ilat, ilon = np.unravel_index(np.argmax(drop), drop.shape)
    return make_pixel(name, mask, ilat, ilon)


def select_pixels(mask, regions, gapmask, low_years=(2015, 2019), ref_years=(2020, 2024)):
    """
    The reference pixels of the exploration:
      * one per region: the pixel of the mask closest to its reference point
        (regions = {name: (lat, lon)});
      * the one that loses the most CCI observations in low_years compared with ref_years;
      * one with no real CCI observation at all in the whole period (100 % gap-filled; the first one
        found if there are several).
    The last two are chosen from the gapmask only, never from soil moisture.
    """
    pixels = []
    for name, (lat, lon) in regions.items():
        pixels.append(nearest_valid_pixel(mask, lat, lon, name))

    drop_name = f"Loses observations {low_years[0]}-{low_years[1]}"
    pixels.append(pixel_largest_drop(gapmask, mask, low_years, ref_years, drop_name))

    first_year = int(gapmask.time.dt.year.min())
    last_year = int(gapmask.time.dt.year.max())
    pixels.append(pixel_lowest_observed(gapmask, mask, (first_year, last_year), "No CCI observations"))
    return pixels
