"""
Download ERA5-Land (volumetric_soil_water_layer_1, 0-7 cm layer)
Region:   Iberian Peninsula
Period:   2010-2024  (matches ESA CCI SM v09.2 coverage, ends Dec 2024)
Sampling: FULL HOURLY (24 values/day)

Requirements:
    pip install cdsapi
    + a ~/.cdsapirc file with your CDS API key

ROBUSTNESS FEATURES:
- Downloads MONTH BY MONTH (180 requests for 2010-2024). Never crashes on
  a single failure.
- Automatic per-month retries (with increasing wait time between attempts).
- Downloads first to a temporary .part file and only renames it to the
  final file when the download completes successfully -> a half-written,
  corrupt .nc is never left behind that a later 'resume' would wrongly accept.
- Resumable: if you relaunch it, it skips the months already completed.
- Failure log written to a file (failures.log) as well as to stdout.
- Final summary: exact list of the months left pending.
- Clean Ctrl+C: you can interrupt without leaving junk behind.

USAGE:
    nohup python3 python_scripts/01_download/download_era5land_sm.py &
    (or use screen/tmux so you don't lose progress when closing the terminal)
"""

import cdsapi
import os
import time
import calendar
import datetime
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------

AREA = [44.5, -10.0, 35.5, 4.5]   # [North, West, South, East]  Iberian Peninsula
START_YEAR = 2010
END_YEAR   = 2024                 # inclusive -- matches CCI v09.2 coverage
HOURS = [f'{h:02d}:00' for h in range(24)]

OUTPUT_DIR = str(config.RAW_ERA5_DIR)
FAILURE_LOG = os.path.join(OUTPUT_DIR, 'failures.log')

MAX_RETRIES = 4          # attempts per month before giving up
BASE_WAIT = 30           # seconds; multiplied on each retry

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------

def log(msg):
    """Print with a timestamp and flush (important under nohup)."""
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)

def record_failure(year, month, error):
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(FAILURE_LOG, 'a') as f:
        f.write(f'{ts}\t{year}-{month:02d}\t{error}\n')

def download_month(client, year, month, target):
    """Download one month. Returns True if OK, False if retries are exhausted."""
    n_days = calendar.monthrange(year, month)[1]
    days = [f'{d:02d}' for d in range(1, n_days + 1)]
    temp_file = target + '.part'

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log(f'  {year}-{month:02d}: attempt {attempt}/{MAX_RETRIES} '
                f'({n_days} days x 24h = {n_days*24} fields)')
            client.retrieve(
                'reanalysis-era5-land',
                {
                    'variable': 'volumetric_soil_water_layer_1',
                    'year':  str(year),
                    'month': f'{month:02d}',
                    'day':   days,
                    'time':  HOURS,
                    'area':  AREA,
                    # Both keys are required to get a plain, un-zipped
                    # NetCDF file. The new CDS backend, by default, returns
                    # a ZIP (sometimes even with a GRIB inside, not NetCDF)
                    # even when 'format': 'netcdf' is used alone -- the file
                    # ends up named .nc but isn't actually a NetCDF, and
                    # tools like Panoply will fail to open it. Confirmed fix
                    # from the ECMWF forum: pass both keys together.
                    'data_format':     'netcdf',
                    'download_format': 'unarchived',
                },
                temp_file,
            )
            # Success: rename temp -> final (atomic operation)
            os.replace(temp_file, target)
            size_mb = os.path.getsize(target) / 1024**2
            log(f'  {year}-{month:02d}: OK ({size_mb:.1f} MB)')
            return True

        except Exception as e:
            # clean up the .part if it was left half-written
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            log(f'  {year}-{month:02d}: attempt {attempt} failed: {e}')
            if attempt < MAX_RETRIES:
                wait = BASE_WAIT * attempt   # increasing back-off
                log(f'  {year}-{month:02d}: retrying in {wait}s...')
                time.sleep(wait)
            else:
                record_failure(year, month, e)
                return False

# ---------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------

def main():
    all_months = [(y, m)
                  for y in range(START_YEAR, END_YEAR + 1)
                  for m in range(1, 13)]

    pending = []
    for year, month in all_months:
        target = os.path.join(OUTPUT_DIR, f'era5land_sm_{year}{month:02d}.nc')
        if not os.path.exists(target):
            pending.append((year, month, target))

    done = len(all_months) - len(pending)
    log(f'Total months in period : {len(all_months)}')
    log(f'Already downloaded      : {done}')
    log(f'Pending now             : {len(pending)}')
    log('-' * 50)

    if not pending:
        log('Nothing pending. Everything is downloaded.')
        return

    client = cdsapi.Client()

    completed = 0
    failed = []

    try:
        for i, (year, month, target) in enumerate(pending, 1):
            log(f'[{i}/{len(pending)}] Processing {year}-{month:02d}')
            ok = download_month(client, year, month, target)
            if ok:
                completed += 1
            else:
                failed.append((year, month))
    except KeyboardInterrupt:
        log('')
        log('INTERRUPTED BY USER (Ctrl+C).')
        log('Progress is saved. Relaunch the script to continue.')

    log('=' * 50)
    log('FINAL SUMMARY')
    log(f'  Completed this session : {completed}')
    log(f'  Failed this session    : {len(failed)}')

    if failed:
        log('  Months left PENDING (retries exhausted):')
        for year, month in failed:
            log(f'     - {year}-{month:02d}')
        log(f'  Details in: {FAILURE_LOG}')
        log('  -> Relaunch the same script to retry only these.')
    else:
        remaining = [(y, m) for y, m in all_months
                     if not os.path.exists(
                         os.path.join(OUTPUT_DIR, f'era5land_sm_{y}{m:02d}.nc'))]
        if remaining:
            log(f'  {len(remaining)} months still not downloaded '
                f'(interruption). Relaunch to continue.')
        else:
            log('  THE WHOLE PERIOD WAS DOWNLOADED SUCCESSFULLY.')
    log('=' * 50)


if __name__ == '__main__':
    main()


