"""
Download E-OBS v34.0e (0.25 deg regular grid, daily) from the Copernicus / ECA&D server.

What E-OBS is: daily fields interpolated from the station series of the ECA&D database
(https://surfobs.climate.copernicus.eu). It uses no model and no satellite, so it is an
independent reference for the precipitation and temperature behind the soil moisture products.
Reference: Cornes et al. (2018), J. Geophys. Res. Atmos. 123, doi:10.1029/2017JD028200.

Files (full period 1950-01-01 to 2026-06-30, all of Europe, about 3.1 GB in total):
    rr ensemble mean     daily precipitation sum (the best estimate)
    rr ensemble spread   5-95 % range of the 20-member ensemble (uncertainty of rr)
    tg ensemble mean     daily mean temperature
    tx ensemble mean     daily maximum temperature
    elevation            elevation of each grid cell (very small)
The files are kept whole (they cannot be rebuilt without downloading again); crop_eobs.py cuts
them to the analysis grid and to 2010-2024.

Resumable: a file that already exists with the size announced by the server is skipped. The
download goes to a .part file that is renamed only when it is complete.

Licence: non-commercial research and education. Acknowledge E-OBS, the UERRA project, the
Copernicus Climate Change Service and the ECA&D data providers.

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\08_climate\\01_download\\download_eobs.py
"""
import datetime
import os
import sys
from pathlib import Path

import requests

# Let Python find config.py, which is in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ---------------- settings ----------------
VERSION = "v34.0e"
BASE_URL = "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.25deg_reg_ensemble"
FILE_NAMES = [
    f"elev_ens_0.25deg_reg_{VERSION}.nc",
    f"rr_ens_mean_0.25deg_reg_{VERSION}.nc",
    f"rr_ens_spread_0.25deg_reg_{VERSION}.nc",
    f"tg_ens_mean_0.25deg_reg_{VERSION}.nc",
    f"tx_ens_mean_0.25deg_reg_{VERSION}.nc",
]
OUTPUT_DIR = config.RAW_EOBS_DIR
CHUNK_BYTES = 8 * 1024 * 1024     # write the download in pieces of 8 MB
REPORT_EVERY_MB = 100             # print the progress every 100 MB


def log(message):
    """Print with a timestamp and flush."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def remote_size(url):
    """Size in bytes that the server announces for this file."""
    response = requests.head(url, timeout=60)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


def download_file(url, path, expected_bytes):
    """Download url to path through a .part file, printing the progress."""
    temp_path = path.with_name(path.name + ".part")
    written = 0
    next_report = REPORT_EVERY_MB
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(temp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                f.write(chunk)
                written = written + len(chunk)
                if written / 1024**2 >= next_report:
                    log(f"  {written / 1024**2:6.0f} / {expected_bytes / 1024**2:.0f} MB")
                    next_report = next_report + REPORT_EVERY_MB

    if written != expected_bytes:
        raise RuntimeError(f"{path.name}: got {written} bytes, expected {expected_bytes}; run again")
    os.replace(temp_path, path)


# ---------------- steps ----------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for file_name in FILE_NAMES:
    url = f"{BASE_URL}/{file_name}"
    path = OUTPUT_DIR / file_name
    expected_bytes = remote_size(url)

    if path.exists() and path.stat().st_size == expected_bytes:
        log(f"{file_name}: already downloaded, skipped")
        continue

    log(f"{file_name}: downloading {expected_bytes / 1024**2:.0f} MB")
    download_file(url, path, expected_bytes)
    log(f"{file_name}: done")

# Checks: every file is there, with the size the server announces
log("=" * 50)
log("CHECKS")
for file_name in FILE_NAMES:
    path = OUTPUT_DIR / file_name
    if not path.exists():
        log(f"  {file_name}: MISSING")
        continue
    log(f"  {file_name}: {path.stat().st_size / 1024**2:.0f} MB")
log("=" * 50)
