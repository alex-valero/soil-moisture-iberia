"""
Download the ESA CCI / C3S land cover maps (CDS dataset 'satellite-land-cover')
Region:   Iberian Peninsula (the 0.25 deg analysis grid plus a ~0.1 deg margin)
Period:   2010-2022 (2023 and 2024 are not yet published in the CDS, checked 27-oct-2026)
Product:  annual maps, 300 m (1/360 deg), 22 LCCS classes ('lccs_class') plus
          4 quality layers (processed_flag, current_pixel_state,
          observation_count, change_count)

Why these choices:
- One request per year: the CDS serves each year with its own version
  (v2_0_7cds up to 2015, v2_1_1 from 2016), and one file per year keeps the
  download resumable.
- The area is the edge of the 0.25 deg grid (lat 35.75-44.0, lon -9.5-4.5) plus
  a ~0.1 deg margin, so no edge cell is cut. The exact crop to the analysis grid
  is done later, when the class fractions are computed.
- 'variable' only accepts 'all', so the quality layers come with the classes.
  They are kept: they may be useful to judge the reliability of the maps.

Requirements:
    pip install cdsapi
    + a ~/.cdsapirc file with your CDS API key
    + the dataset licence accepted once on the CDS web page (Download tab)

Robustness (same scheme as 01_download/download_era5land_sm.py):
- Writes to a temporary .part file and only renames it when complete.
- Resumable: years already downloaded are skipped.
- Per-year retries with increasing waits; failures logged in failures.log.
- The CDS may deliver a ZIP instead of a NetCDF; in that case the .nc inside
  is extracted and the ZIP is deleted.

USAGE (from the project root, with the environment activated):
    python python_scripts\\07_land_cover\\download_cci_lc.py
"""

import cdsapi
import datetime
import os
import sys
import time
import zipfile
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------

AREA = [44.1, -9.6, 35.65, 4.6]   # [North, West, South, East]: 0.25 deg grid edges + ~0.1 deg
START_YEAR = 2010
END_YEAR = 2022                   # inclusive -- last year available in the CDS
LAST_YEAR_OF_OLD_VERSION = 2015   # years <= 2015 use v2_0_7cds, later years v2_1_1
OLD_VERSION = 'v2_0_7cds'
NEW_VERSION = 'v2_1_1'

OUTPUT_DIR = str(config.RAW_CCI_LC_DIR)
FAILURE_LOG = os.path.join(OUTPUT_DIR, 'failures.log')

MAX_RETRIES = 4          # attempts per year before giving up
BASE_WAIT = 30           # seconds; multiplied on each retry

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------

def log(msg):
    """Print with a timestamp and flush."""
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


def record_failure(year, error):
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(FAILURE_LOG, 'a') as f:
        f.write(f'{ts}\t{year}\t{error}\n')


def target_path(year):
    return os.path.join(OUTPUT_DIR, f'cci_lc_{year}.nc')


def unzip_if_needed(downloaded_file, target):
    """
    If the downloaded file is a ZIP, extract the single .nc inside it to `target`.
    If it is already a NetCDF, just rename it to `target`.
    """
    if not zipfile.is_zipfile(downloaded_file):
        os.replace(downloaded_file, target)
        return

    with zipfile.ZipFile(downloaded_file) as archive:
        nc_names = []
        for name in archive.namelist():
            if name.endswith('.nc'):
                nc_names.append(name)
        if len(nc_names) != 1:
            raise RuntimeError(f'expected one .nc inside the ZIP, found: {archive.namelist()}')

        temp_nc = target + '.part.nc'
        with archive.open(nc_names[0]) as source, open(temp_nc, 'wb') as destination:
            destination.write(source.read())

    os.replace(temp_nc, target)
    os.remove(downloaded_file)


def download_year(client, year, target):
    """Download one year. Returns True if OK, False if retries are exhausted."""
    if year <= LAST_YEAR_OF_OLD_VERSION:
        version = OLD_VERSION
    else:
        version = NEW_VERSION
    temp_file = target + '.part'

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log(f'  {year}: attempt {attempt}/{MAX_RETRIES} (version {version})')
            client.retrieve(
                'satellite-land-cover',
                {
                    'variable': 'all',
                    'year': [str(year)],
                    'version': [version],
                    'area': AREA,
                },
                temp_file,
            )
            unzip_if_needed(temp_file, target)
            size_mb = os.path.getsize(target) / 1024**2
            log(f'  {year}: OK ({size_mb:.1f} MB)')
            return True

        except Exception as e:
            # clean up any half-written temporary file
            for leftover in [temp_file, target + '.part.nc']:
                if os.path.exists(leftover):
                    try:
                        os.remove(leftover)
                    except OSError:
                        pass
            log(f'  {year}: attempt {attempt} failed: {e}')
            if attempt < MAX_RETRIES:
                wait = BASE_WAIT * attempt   # increasing back-off
                log(f'  {year}: retrying in {wait}s...')
                time.sleep(wait)
            else:
                record_failure(year, e)
                return False


def check_files(years):
    """Final check: open each file and print its size, extent and variables."""
    log('CHECKS')
    for year in years:
        target = target_path(year)
        if not os.path.exists(target):
            log(f'  {year}: MISSING')
            continue
        ds = xr.open_dataset(target)
        if 'lccs_class' not in ds:
            log(f'  {year}: WARNING, no lccs_class variable. Variables: {list(ds.data_vars)}')
            ds.close()
            continue
        lat = ds['lat']
        lon = ds['lon']
        log(f'  {year}: lccs_class {dict(ds["lccs_class"].sizes)}, '
            f'lat {float(lat.min()):.3f} to {float(lat.max()):.3f}, '
            f'lon {float(lon.min()):.3f} to {float(lon.max()):.3f}, '
            f'variables {list(ds.data_vars)}')
        ds.close()

# ---------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------

def main():
    all_years = list(range(START_YEAR, END_YEAR + 1))

    pending = []
    for year in all_years:
        if not os.path.exists(target_path(year)):
            pending.append(year)

    log(f'Total years in period : {len(all_years)}')
    log(f'Already downloaded    : {len(all_years) - len(pending)}')
    log(f'Pending now           : {len(pending)}')
    log('-' * 50)

    failed = []
    if pending:
        client = cdsapi.Client()
        try:
            for i, year in enumerate(pending, 1):
                log(f'[{i}/{len(pending)}] Processing {year}')
                ok = download_year(client, year, target_path(year))
                if not ok:
                    failed.append(year)
        except KeyboardInterrupt:
            log('')
            log('INTERRUPTED BY USER (Ctrl+C). Relaunch the script to continue.')

    log('=' * 50)
    if failed:
        log(f'Years left PENDING (retries exhausted): {failed}')
        log(f'Details in: {FAILURE_LOG}. Relaunch the same script to retry them.')
    check_files(all_years)
    log('=' * 50)


if __name__ == '__main__':
    main()
