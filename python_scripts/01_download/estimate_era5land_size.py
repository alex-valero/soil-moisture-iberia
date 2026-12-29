"""
Estimate the total download size of the ERA5-Land hourly soil-moisture
dataset (Iberian Peninsula, 2010-2025, volumetric_soil_water_layer_1).

It works in two modes:

  1) THEORETICAL (instant, no download):
     Computes the raw uncompressed size from grid cells x time steps x 4 bytes,
     and shows a plausible compressed range. This is only a rough guide because
     the real NetCDF compression factor depends on how much sea (NaN) falls in
     the box and how smooth the field is -- neither of which can be known
     without looking at the actual data.

  2) REAL SAMPLE (downloads ONE month, needs cdsapi + ~/.cdsapirc):
     Downloads a single month, measures its real size on disk, and extrapolates
     to the full period. This is the trustworthy number.

USAGE:
    python3 estimate_era5land_size.py            # theoretical only
    python3 estimate_era5land_size.py --sample   # also download 1 real month
"""

import sys
import calendar

# ---------------------------------------------------------------
# CONFIGURATION (must match the download script)
# ---------------------------------------------------------------

AREA = [44.5, -10.0, 35.5, 4.5]   # [North, West, South, East]
START_YEAR = 2010
END_YEAR   = 2024                 # inclusive
RESOLUTION = 0.1                  # ERA5-Land native grid (degrees)
HOURS_PER_DAY = 24
BYTES_PER_VALUE = 4               # float32
SAMPLE_YEAR = 2015                # month used for the real-size sample
SAMPLE_MONTH = 1


def human(mb):
    """Format a size in MB as MB or GB."""
    return f'{mb/1024:.2f} GB' if mb >= 1024 else f'{mb:.0f} MB'


def grid_cells():
    north, west, south, east = AREA
    n_lat = int(round((north - south) / RESOLUTION)) + 1
    n_lon = int(round((east - west) / RESOLUTION)) + 1
    return n_lat, n_lon


def count_days():
    total = 0
    for year in range(START_YEAR, END_YEAR + 1):
        for month in range(1, 13):
            total += calendar.monthrange(year, month)[1]
    return total


# ---------------------------------------------------------------
# 1) THEORETICAL ESTIMATE
# ---------------------------------------------------------------

def theoretical_estimate():
    n_lat, n_lon = grid_cells()
    cells = n_lat * n_lon
    days = count_days()
    steps = days * HOURS_PER_DAY
    fields = steps                      # one variable, one field per time step
    raw_mb = cells * steps * BYTES_PER_VALUE / 1024**2

    # Realistic compression range for a soil-moisture field with sea NaNs:
    # roughly 2x (conservative) to 4x (lots of NaN/smooth field).
    comp_hi = raw_mb / 2
    comp_lo = raw_mb / 4

    print('=' * 58)
    print('THEORETICAL ESTIMATE (no download)')
    print('=' * 58)
    print(f'Grid (0.1 deg)        : {n_lat} lat x {n_lon} lon = {cells:,} cells')
    print(f'Period                : {START_YEAR}-{END_YEAR} '
          f'({END_YEAR-START_YEAR+1} years)')
    print(f'Days in period        : {days:,}')
    print(f'Hourly time steps     : {steps:,}')
    print(f'Total fields (1 var)  : {fields:,}')
    print(f'Number of requests    : {(END_YEAR-START_YEAR+1)*12} (one per month)')
    print('-' * 58)
    print(f'Raw (uncompressed)    : {human(raw_mb)}')
    print(f'Compressed (estimate) : ~{human(comp_lo)} - {human(comp_hi)}')
    print('=' * 58)
    print('NOTE: the compressed range is a guess. Use --sample for a')
    print('      real, trustworthy figure based on one downloaded month.')
    print()
    return raw_mb


# ---------------------------------------------------------------
# 2) REAL SAMPLE (downloads ONE month)
# ---------------------------------------------------------------

def real_sample():
    import os
    import cdsapi

    print('=' * 58)
    print('REAL SAMPLE (downloading one month)')
    print('=' * 58)

    n_days = calendar.monthrange(SAMPLE_YEAR, SAMPLE_MONTH)[1]
    days = [f'{d:02d}' for d in range(1, n_days + 1)]
    hours = [f'{h:02d}:00' for h in range(HOURS_PER_DAY)]
    sample_file = f'_sample_{SAMPLE_YEAR}{SAMPLE_MONTH:02d}.nc'

    print(f'Requesting {SAMPLE_YEAR}-{SAMPLE_MONTH:02d} '
          f'({n_days} days x 24h)... this may sit in the CDS queue a while.')

    client = cdsapi.Client()
    client.retrieve(
        'reanalysis-era5-land',
        {
            'variable': 'volumetric_soil_water_layer_1',
            'year':  str(SAMPLE_YEAR),
            'month': f'{SAMPLE_MONTH:02d}',
            'day':   days,
            'time':  hours,
            'area':  AREA,
            'format': 'netcdf',   # new CDS: may be 'data_format'
        },
        sample_file,
    )

    sample_mb = os.path.getsize(sample_file) / 1024**2
    mb_per_day = sample_mb / n_days
    total_days = count_days()
    projected_mb = mb_per_day * total_days

    print('-' * 58)
    print(f'Sample month size     : {human(sample_mb)} ({n_days} days)')
    print(f'Size per day          : {sample_mb/n_days:.2f} MB/day')
    print(f'Total days in period  : {total_days:,}')
    print(f'PROJECTED FULL SIZE   : {human(projected_mb)}')
    print('=' * 58)
    print(f'(sample file kept as {sample_file}; delete it if you do not need it)')
    print()


# ---------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------

if __name__ == '__main__':
    theoretical_estimate()
    if '--sample' in sys.argv:
        try:
            real_sample()
        except Exception as e:
            print(f'Sample download failed: {e}')
            print('Check your ~/.cdsapirc, and if it is a validation error try')
            print("changing 'format' to 'data_format' in the request.")