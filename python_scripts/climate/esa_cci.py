"""
Read ESA CCI files from the CEDA archive through OPeNDAP, cut to Iberia, without downloading the global
files (an LST monthly file is about 2 GB for the whole globe; the Iberia box is a few MB).

OPeNDAP: the THREDDS server of CEDA (https://data.cci.ceda.ac.uk/thredds/) lets xarray open a remote
file and read only the part that is asked for. Open access, no account needed.
"""
import time

import numpy as np
import requests
import xarray as xr

OPENDAP_BASE = "https://data.cci.ceda.ac.uk/thredds/dodsC/esacci/"
FILE_SERVER_BASE = "https://data.cci.ceda.ac.uk/thredds/fileServer/esacci/"

# Edges of the 0.25 deg analysis grid (centres 35.875 .. 43.875 N and -9.375 .. 4.375 E)
LAT_SOUTH = 35.75
LAT_NORTH = 44.0
LON_WEST = -9.5
LON_EAST = 4.5


def remote_file_exists(relative_path):
    """True if the file (path relative to esacci/) is on the CEDA server. Some months are missing."""
    response = requests.head(FILE_SERVER_BASE + relative_path, timeout=60)
    return response.status_code == 200


def read_iberia_box(relative_path, variables, max_attempts=4, wait_seconds=30):
    """
    Open one remote file (path relative to esacci/) and read the given variables inside the box of the
    analysis grid. Latitude is returned from north to south, as in the rest of the project.
    Retries a few times, because a remote read can fail now and then. Returns an xarray Dataset.
    """
    url = OPENDAP_BASE + relative_path
    for attempt in range(1, max_attempts + 1):
        try:
            remote = xr.open_dataset(url)
            if remote["lat"].values[0] < remote["lat"].values[-1]:
                lat_slice = slice(LAT_SOUTH, LAT_NORTH)
            else:
                lat_slice = slice(LAT_NORTH, LAT_SOUTH)
            box = remote[variables].sel(lat=lat_slice, lon=slice(LON_WEST, LON_EAST)).load()
            remote.close()
            return box.sortby("lat", ascending=False)
        except Exception as error:
            if attempt == max_attempts:
                raise
            print(f"    attempt {attempt} failed ({error}); retrying in {wait_seconds * attempt} s", flush=True)
            time.sleep(wait_seconds * attempt)


def check_box(box, n_lat, n_lon):
    """The box has the expected number of cells and lies inside the edges of the analysis grid."""
    assert box.sizes["lat"] == n_lat and box.sizes["lon"] == n_lon, f"box of {dict(box.sizes)}"
    assert np.all(box["lat"].values > LAT_SOUTH) and np.all(box["lat"].values < LAT_NORTH)
    assert np.all(box["lon"].values > LON_WEST) and np.all(box["lon"].values < LON_EAST)
