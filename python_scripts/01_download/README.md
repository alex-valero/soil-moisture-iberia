# 01_download: ERA5-Land download

| Script | What it does |
|---|---|
| `estimate_era5land_size.py` | Estimates the download size. With `--sample` it downloads one real month and extrapolates. |
| `download_era5land_sm.py` | Downloads hourly `swvl1` month by month (180 requests) to `Data/SM/era5_land_SM/`. |
| `download_era5land_sm_monthly.py` | Downloads the ERA5-Land monthly means of `swvl1`, 1991-2024, one CDS request per year (resumable), to `Data/SM/era5_land_SM_monthly/`. The known error of the monthly product only affects accumulated variables, not soil moisture. |

The download can be resumed: it skips months already downloaded, writes to a `.part` file first and only renames it when finished, retries each month with increasing waits and logs failures in `failures.log`.

It needs a `~/.cdsapirc` with the CDS key.

**Known pitfall:** with the new CDS API, to receive a real NetCDF (and not a zip with a `.nc` extension) you must pass both `'data_format': 'netcdf'` and `'download_format': 'unarchived'`. `estimate_era5land_size.py --sample` still uses `'format': 'netcdf'`.
