"""
Station network of E-OBS: read the station list of a version and compute, for each pixel, the distance
to the nearest station that is active in a given year.

The list (stations_info_<var>_<version>.txt, from https://knmi-ecad-assets-prd.s3.amazonaws.com/
ensembles/data/) gives every station used in that E-OBS version with its start and stop date; it was
pointed to by the ECA&D team (e-mail of Nov 2026). It does NOT give the gaps between start and stop,
so a station counted as active in a year may have missing days in it (optimistic count).
"""
import numpy as np

EARTH_RADIUS_KM = 6371.0


def read_station_list(path, lat_min, lat_max, lon_min, lon_max):
    """
    Stations of the list inside the box, from every country. Returns a dictionary of numpy arrays:
    lat, lon (degrees), start and stop (dates as integers YYYYMMDD) and country (text).
    """
    lats = []
    lons = []
    starts = []
    stops = []
    countries = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            lat = float(parts[3])
            lon = float(parts[4])
            if lat < lat_min or lat > lat_max or lon < lon_min or lon > lon_max:
                continue
            lats.append(lat)
            lons.append(lon)
            starts.append(int(parts[6].strip().replace("-", "")))
            stops.append(int(parts[7].strip().replace("-", "")))
            countries.append(parts[2].strip())
    return {"lat": np.array(lats), "lon": np.array(lons), "start": np.array(starts),
            "stop": np.array(stops), "country": np.array(countries)}


def active_in_year(stations, year):
    """True for the stations whose period (start to stop) touches the year."""
    first_day = year * 10000 + 101
    last_day = year * 10000 + 1231
    return (stations["start"] <= last_day) & (stations["stop"] >= first_day)


def great_circle_km(lat_a, lon_a, lat_b, lon_b):
    """Distance in km between points (degrees) on a sphere (haversine formula). Works with arrays."""
    lat_a = np.radians(lat_a)
    lat_b = np.radians(lat_b)
    delta_lat = lat_b - lat_a
    delta_lon = np.radians(lon_b) - np.radians(lon_a)
    h = np.sin(delta_lat / 2) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def nearest_station_distance(grid_lat, grid_lon, station_lat, station_lon):
    """
    Map (n_lat, n_lon) of the distance in km from each pixel centre to the nearest of the stations.
    grid_lat and grid_lon are the 1D coordinates of the grid.
    """
    if len(station_lat) == 0:
        raise ValueError("no stations")
    distance = np.zeros((len(grid_lat), len(grid_lon)))
    for i in range(len(grid_lat)):
        for j in range(len(grid_lon)):
            to_every_station = great_circle_km(grid_lat[i], grid_lon[j], station_lat, station_lon)
            distance[i, j] = to_every_station.min()
    return distance


def distance_by_year(grid_lat, grid_lon, stations, years):
    """Dictionary year -> map (n_lat, n_lon) of the distance (km) to the nearest station active that year."""
    distances = {}
    for year in years:
        active = active_in_year(stations, year)
        distances[year] = nearest_station_distance(grid_lat, grid_lon, stations["lat"][active],
                                                   stations["lon"][active])
    return distances


def worst_distance(distances, years):
    """Map (n_lat, n_lon) of the largest distance (km) over the given years, from distance_by_year."""
    maps = []
    for year in years:
        maps.append(distances[year])
    return np.max(np.stack(maps), axis=0)


def distance_class(distance, edges_km):
    """
    Class of each distance: 0 below edges_km[0], 1 between edges_km[0] and edges_km[1], and so on
    (a distance equal to an edge goes to the class above it). Works with arrays.
    """
    return np.searchsorted(np.asarray(edges_km), distance, side="right")
