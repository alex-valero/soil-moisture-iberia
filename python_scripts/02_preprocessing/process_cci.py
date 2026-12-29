"""
Processing of CCI SM GAPFILLED (5479 daily files, 2010-2024) for the soil moisture TFM.

What it does:
1. Opens and concatenates the ~5475 daily files (2010-2024), organized in
   per-year subfolders.
2. Crops from the global grid (720x1440, 0.25 degrees) to the agreed
   Iberian Peninsula + Balearic Islands bbox.
3. Saves a single NetCDF with the variables: sm, sm_original, sm_smoothed,
   sm_uncertainty, gapmask, frozenmask.

Important note found while inspecting the real files: each file's global
time_coverage_start/end attribute does NOT match the actual date of the
data (e.g. the 2010-01-01 file carries "20100626" in that attribute). The
file's actual `time` coordinate IS correct and is what is used here for
indexing - this does not affect processing, but is noted in case it needs
to be cited in the thesis.

Usage: paths come from config.py (edit them there if needed), and run with Python
(xarray + netCDF4 + dask installed).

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

INPUT_DIR = config.RAW_CCI_DIR
OUTPUT_FILE = config.CCI_DAILY

YEARS = range(2010, 2025)  # 2010-2024 inclusive

# Same bbox as ERA5-Land
LAT_MIN, LAT_MAX = 35.8, 43.9
LON_MIN, LON_MAX = -9.6, 4.4

VARS_TO_KEEP = ["sm", "sm_original", "sm_smoothed", "sm_uncertainty", "gapmask", "frozenmask"]

TIME_DIM = "time"  # confirmed on real files (2010 and 2024)


def collect_files(input_dir: Path, years) -> list[Path]:
    """Collect all daily files across all per-year subfolders."""
    files = []
    for year in years:
        year_dir = input_dir / str(year)
        if not year_dir.is_dir():
            print(f"Warning: folder {year_dir} does not exist, skipping.")
            continue
        year_files = sorted(year_dir.glob("ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED_GAPFILLED-*-fv09.2.nc"))
        print(f"  {year}: {len(year_files)} files")
        files.extend(year_files)
    return files


def open_all_days(files: list[Path]) -> xr.Dataset:
    """Open and concatenate all daily files into a single dataset.

    Variables are cropped BEFORE concatenation (preprocess) to avoid
    loading the full global grid x all variables x 5475 days into memory
    at once.

    This step is lazy (Dask only reads each file's metadata here, not its
    actual data), so it runs fast; a counter is printed every 365 files
    (roughly once per year) just to confirm it is progressing.
    """
    n_files = len(files)

    def _preprocess(ds):
        ds = ds[VARS_TO_KEEP]
        ds = ds.sel(
            lat=slice(LAT_MAX, LAT_MIN),  # lat in CCI is also descending (89.88 -> -89.88)
            lon=slice(LON_MIN, LON_MAX),
        )
        _preprocess.counter += 1
        if _preprocess.counter % 365 == 0 or _preprocess.counter == n_files:
            pct = 100 * _preprocess.counter / n_files
            print(f"  Reading metadata: {_preprocess.counter}/{n_files} files ({pct:.0f}%)")
        return ds

    _preprocess.counter = 0

    ds = xr.open_mfdataset(
        files,
        combine="by_coords",
        preprocess=_preprocess,
        chunks={TIME_DIM: 365},  # ~1 year per chunk
        engine="netcdf4",
    )
    return ds


def main():
    print("Collecting list of CCI files by year...")
    files = collect_files(INPUT_DIR, YEARS)
    print(f"Total files found: {len(files)}")
    if not files:
        raise FileNotFoundError("No CCI files found. Check INPUT_DIR and the file name pattern.")

    print("Opening, cropping and concatenating (this may take several minutes)...")
    ds = open_all_days(files)

    print(f"Final dimensions: {dict(ds.sizes)}")

    ds.attrs.update(
        {
            "title": "ESA CCI SM COMBINED GAPFILLED - Iberian Peninsula + Balearic Islands - 2010-2024",
            "source": "ESA CCI Soil Moisture GAPFILLED v09.2 (TU Wien Research Data, c0wbr-xf278)",
            "bbox_lat": f"{LAT_MIN} to {LAT_MAX}",
            "bbox_lon": f"{LON_MIN} to {LON_MAX}",
            "processing": "Cropped from global 0.25deg grid to Iberian bbox; variables kept: "
                          + ", ".join(VARS_TO_KEEP),
            "note_metadata_inconsistency": (
                "The global time_coverage_start/end attributes of the original "
                "files do not always match the actual date of the data "
                "(see the 'time' coordinate, which is correct and used here)."
            ),
        }
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving result to {OUTPUT_FILE} ...")
    print("(This is the actual heavy computation - reading all 5479 files, "
          "cropping and writing to disk. A live progress bar follows.)")

    encoding = {var: {"zlib": True, "complevel": 4} for var in ds.data_vars}

    # to_netcdf() with compute=False returns a lazy "delayed" write job
    # instead of executing it immediately. Wrapping the actual execution
    # (dask.compute) in a ProgressBar shows a live percentage while Dask
    # processes the data chunk by chunk.
    delayed_write = ds.to_netcdf(OUTPUT_FILE, encoding=encoding, compute=False)
    with ProgressBar():
        dask.compute(delayed_write)

    print("Done.")
    print(ds)


if __name__ == "__main__":
    main()
