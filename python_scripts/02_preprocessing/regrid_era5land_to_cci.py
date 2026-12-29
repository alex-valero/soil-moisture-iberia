"""
Conservative (area-weighted) regridding of ERA5-Land soil moisture (0.1 deg)
onto the CCI SM grid (0.25 deg), for the Iberian Peninsula bbox.

Why this approach:
  - Both source and target grids are regular lat/lon grids (not curvilinear
    or projected), so a full 2D conservative regrid (as done by xESMF/ESMF/CDO)
    is mathematically separable into two independent 1D problems: one along
    latitude, one along longitude. This avoids depending on ESMF/xESMF, which
    is notoriously hard to install on Windows.
  - We regrid FROM the finer product (ERA5-Land, 0.1 deg) TO the coarser
    product's grid (CCI, 0.25 deg) using an area-weighted average. This is
    physically honest: we never fabricate spatial detail that the coarser
    product doesn't have. This is standard practice in soil moisture product
    intercomparison studies.
  - Only the two daily ERA5-Land variables (swvl1_daily_mean, swvl1_daily_00utc)
    are regridded, not the full hourly swvl1 series - regridding 131k hourly
    timesteps spatially would be expensive and is not needed for the daily/
    annual trend analysis in Layer B.

Progress bar:
  - The source arrays are opened as dask-backed (chunked along the "day"
    dimension) instead of being loaded fully into memory up front. The
    actual computation (the two-pass lat/lon regrid) stays lazy until
    to_netcdf() is called, and that call is wrapped in dask's ProgressBar
    so you get a live progress bar while it computes and writes.

The regridding functions are in preprocessing/regrid.py (moved there on 4-nov-2026, unchanged).

Usage:
    python regrid_era5land_to_cci.py
    (paths come from config.py)
"""
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402
from preprocessing.regrid import conservative_regrid, overlap_weights_1d  # noqa: E402

# --- Paths (edit if files move) ---
ERA5_PATH = str(config.ERA5_DAILY)
CCI_PATH = str(config.CCI_DAILY)
OUTPUT_PATH = str(config.ERA5_DAILY_REGRID)

# How many days per dask chunk. Smaller = less peak memory, more chunks
# (more overhead); larger = more memory, fewer chunks. 500 is a safe default
# for a laptop with a few GB of free RAM; lower it (e.g. 100) if you hit
# memory errors.
CHUNK_DAYS = 500


def main() -> None:
    print(f"Reading ERA5-Land (source): {ERA5_PATH}")
    # chunks={"day": CHUNK_DAYS} makes xarray load this as dask arrays,
    # split into blocks along the "day" dimension only (lat/lon stay whole
    # per chunk, since the regrid needs the full lat/lon extent anyway).
    # Nothing is actually read into memory yet - this is all lazy.
    era5 = xr.open_dataset(ERA5_PATH, chunks={"day": CHUNK_DAYS})

    print(f"Reading CCI (target grid reference): {CCI_PATH}")
    cci = xr.open_dataset(CCI_PATH, decode_times=False)
    tgt_lat = cci["lat"].values
    tgt_lon = cci["lon"].values
    cci.close()

    src_lat = era5["latitude"].values
    src_lon = era5["longitude"].values

    print("Building 1D conservative regridding weight matrices...")
    lat_weights = overlap_weights_1d(src_lat, tgt_lat)
    lon_weights = overlap_weights_1d(src_lon, tgt_lon)
    print(f"  lat weights shape: {lat_weights.shape} (source -> target)")
    print(f"  lon weights shape: {lon_weights.shape} (source -> target)")

    out_vars = {}
    for var_name in ["swvl1_daily_mean", "swvl1_daily_00utc"]:
        print(f"Setting up regrid graph for {var_name} (lazy, not computed yet)...")
        regridded = conservative_regrid(
            era5[var_name],
            lat_weights, lon_weights,
            lat_dim="latitude", lon_dim="longitude",
            tgt_lat=tgt_lat, tgt_lon=tgt_lon,
            tgt_lat_name="lat", tgt_lon_name="lon",
        )
        out_vars[var_name] = regridded

    out_ds = xr.Dataset(
        out_vars,
        coords={"day": era5["day"].values, "lat": tgt_lat, "lon": tgt_lon},
        attrs={
            "title": "ERA5-Land swvl1 (0-7cm), regridded to CCI SM 0.25deg grid - Iberian Peninsula",
            "source": "Derived from era5land_sm_iberia_2010_2024.nc",
            "processing": (
                "Conservative (area-weighted) regridding from native 0.1deg grid "
                "to the CCI SM 0.25deg grid, computed as separable 1D weights "
                "along latitude and longitude (regular lat/lon grids)."
            ),
        },
    )

    print(f"Computing regrid and saving to: {OUTPUT_PATH}")
    print("(this is where the actual work happens - watch the progress bar below)")
    encoding = {v: {"zlib": True, "complevel": 4} for v in out_ds.data_vars}
    with ProgressBar():
        out_ds.to_netcdf(OUTPUT_PATH, encoding=encoding)

    print("\nSanity check (conservation of the domain mean):")
    for var_name in ["swvl1_daily_mean", "swvl1_daily_00utc"]:
        day0 = era5["day"].values[100]
        original_mean = float(era5[var_name].sel(day=day0).mean(skipna=True).values)
        regridded_mean = float(out_ds[var_name].sel(day=day0).mean(skipna=True).values)
        print(f"  {var_name} (day={day0}): "
              f"original domain mean = {original_mean:.6f}, "
              f"regridded domain mean = {regridded_mean:.6f}, "
              f"diff = {abs(original_mean - regridded_mean):.6f}")

    era5.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
