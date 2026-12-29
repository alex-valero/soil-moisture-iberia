"""
Processing of ERA5-Land (swvl1, hourly) for the soil moisture TFM.

What it does:
1. Opens and concatenates the 180 monthly hourly files (2010-2024).
2. Crops to the Iberian Peninsula + Balearic Islands bbox (with margin).
3. Computes the daily mean (swvl1_daily_mean).
4. Extracts the instantaneous value at 00:00 UTC for each day
   (swvl1_daily_00utc), to have a value directly comparable in time with
   CCI (which is a single daily observation at 00:00).
5. Saves everything into a single output NetCDF with the three variables.

Usage: paths come from config.py (edit them there if needed), and run with Python
(xarray + netCDF4 + dask installed: pip install xarray netCDF4 dask).

Progress reporting: opening the files with xarray/Dask is lazy - it only
reads metadata (dimensions, coordinates), not the actual data, so it
finishes almost instantly and there is nothing to show progress for at
that stage. The real, heavy computation happens only once, at the final
save step (to_netcdf), which is where Dask's ProgressBar is attached below
to show a live percentage.
"""

import dask
import xarray as xr
from pathlib import Path
from dask.diagnostics import ProgressBar

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_DIR = config.RAW_ERA5_DIR
OUTPUT_FILE = config.ERA5_DAILY

# Agreed bbox: Iberian Peninsula + Balearic Islands, with an unavoidable
# margin of Morocco/Algeria to the south and southern France to the north.
LAT_MIN, LAT_MAX = 35.8, 43.9
LON_MIN, LON_MAX = -9.6, 4.4

TIME_DIM = "valid_time"  # confirmed on real files (2010 and 2024)


def open_all_months(input_dir: Path) -> xr.Dataset:
    """Open and concatenate the 180 monthly files into a single dataset.

    This step is fast and shows a simple file-by-file counter: opening with
    Dask is lazy, so xarray only reads each file's metadata here, not its
    actual data. Nothing is actually loaded into memory yet.
    """
    files = sorted(input_dir.glob("era5land_sm_*.nc"))
    if not files:
        raise FileNotFoundError(f"No era5land_sm_*.nc files found in {input_dir}")
    n_files = len(files)
    print(f"Found {n_files} monthly files.")

    def _preprocess(ds):
        # 'expver' (ECMWF final vs. preliminary ERA5T tag) and 'number'
        # (ensemble member id) add nothing to the analysis, and their value
        # can differ between monthly files, which breaks concatenation.
        drop = [v for v in ("expver", "number") if v in ds.coords or v in ds.variables]
        ds = ds.drop_vars(drop) if drop else ds
        _preprocess.counter += 1
        if _preprocess.counter % 12 == 0 or _preprocess.counter == n_files:
            pct = 100 * _preprocess.counter / n_files
            print(f"  Reading metadata: {_preprocess.counter}/{n_files} files ({pct:.0f}%)")
        return ds

    _preprocess.counter = 0

    ds = xr.open_mfdataset(
        files,
        combine="by_coords",
        preprocess=_preprocess,
        chunks={TIME_DIM: 744},  # ~1 month per chunk, to avoid loading everything into RAM
        engine="netcdf4",
    )
    return ds


def crop_bbox(ds: xr.Dataset) -> xr.Dataset:
    """Crop the dataset to the Iberian Peninsula + Balearic Islands bbox.

    latitude in ERA5-Land is in descending order (44.5 -> 35.5), so the
    slice must go from largest to smallest.
    """
    ds_cropped = ds.sel(
        latitude=slice(LAT_MAX, LAT_MIN),
        longitude=slice(LON_MIN, LON_MAX),
    )
    return ds_cropped


def compute_daily_products(ds: xr.Dataset) -> xr.Dataset:
    """Compute the daily mean and the instantaneous 00:00 UTC value.

    IMPORTANT: swvl1 (hourly) and the two daily variables CANNOT share the
    same time dimension name in the same Dataset: they have different
    lengths (one row per hour vs. one per day), and if both are called
    "valid_time", xarray forces them to align on the same axis and the
    result comes out malformed (verified with real data: the daily
    variables ended up with the hourly length instead of the daily one).
    That's why the daily variables' dimension is explicitly renamed to "day".
    """
    swvl1 = ds["swvl1"]

    # Daily mean (of the 24 hours)
    daily_mean = swvl1.resample({TIME_DIM: "1D"}).mean(dim=TIME_DIM)
    daily_mean = daily_mean.rename({TIME_DIM: "day"})
    daily_mean.name = "swvl1_daily_mean"

    # Instantaneous value at 00:00 UTC (direct selection, no interpolation)
    at_00utc = swvl1.sel({TIME_DIM: swvl1[TIME_DIM].dt.hour == 0})
    at_00utc = at_00utc.rename({TIME_DIM: "day"})
    at_00utc.name = "swvl1_daily_00utc"

    out = xr.Dataset(
        {
            "swvl1": ds["swvl1"],  # full hourly series, untouched (dim: valid_time)
            "swvl1_daily_mean": daily_mean,  # dim: day
            "swvl1_daily_00utc": at_00utc,  # dim: day
        }
    )
    return out


def main():
    print("Opening and concatenating ERA5-Land files...")
    ds = open_all_months(INPUT_DIR)

    print(f"Original dimensions: {dict(ds.sizes)}")
    print("Cropping to Iberian Peninsula + Balearic Islands bbox...")
    ds = crop_bbox(ds)
    print(f"Dimensions after cropping: {dict(ds.sizes)}")

    print("Computing daily mean and 00:00 UTC extraction...")
    ds_out = compute_daily_products(ds)

    # Basic traceability metadata
    ds_out.attrs.update(
        {
            "title": "ERA5-Land swvl1 (0-7cm) - Iberian Peninsula + Balearic Islands - 2010-2024",
            "source": "ERA5-Land hourly, ECMWF, via CDS API",
            "bbox_lat": f"{LAT_MIN} to {LAT_MAX}",
            "bbox_lon": f"{LON_MIN} to {LON_MAX}",
            "processing": "Cropped to bbox; daily mean and 00UTC instantaneous computed from hourly swvl1",
        }
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving result to {OUTPUT_FILE} ...")
    print("(This is the actual heavy computation - reading all files, cropping, "
          "resampling and writing to disk. A live progress bar follows.)")

    encoding = {var: {"zlib": True, "complevel": 4} for var in ds_out.data_vars}

    # to_netcdf() with compute=False returns a lazy "delayed" write job
    # instead of executing it immediately. Wrapping the actual execution
    # (dask.compute) in a ProgressBar shows a live percentage while Dask
    # processes the data chunk by chunk.
    delayed_write = ds_out.to_netcdf(OUTPUT_FILE, encoding=encoding, compute=False)
    with ProgressBar():
        dask.compute(delayed_write)

    print("Done.")
    print(ds_out)


if __name__ == "__main__":
    main()
