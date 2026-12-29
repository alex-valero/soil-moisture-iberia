"""
Temporal aggregation (monthly + dekad) of ERA5-Land (regridded) and CCI SM,
after applying the common valid-pixel mask, as input for the ROCK PCA.

Pipeline:
  1. Load daily\\era5land_..._regridded_025deg.nc, daily\\cci_sm_iberia_2010_2024.nc
     and masks\\valid_data_fraction.nc (variable "common_mask_full", n=1173).
  2. Apply common_mask_full to both products with .where(...) before aggregating.
     In practice this only trims ERA5-Land's 116 extra cells, since CCI's own
     mask is an exact subset of the common mask.
  3. Monthly aggregation (t=180): resample over day/time to calendar months.
  4. Dekad aggregation (t=540, agrometeorological convention: day 1-10 = dekad 1,
     11-20 = dekad 2, 21-end of month = dekad 3): each day is assigned the start
     date of its dekad, then grouped by that date.
  5. Save 4 files: era5_monthly.nc, cci_monthly.nc under aggregated\\monthly\\;
     era5_dekad.nc, cci_dekad.nc under aggregated\\dekad\\.

Aggregation criterion: simple arithmetic mean of all valid days within each
period (confirmed with the user, 25 sept 2026). Not weighted by the number of
valid days per period, since the daily series has no temporal gaps 2010-2024
(confirmed in Bloque A verification) - a weighted mean would be more complex
to implement without changing the numeric result.

No dask/ProgressBar here: the grid is small (33x56 = 1848 cells) and the
computation (resample/groupby mean over ~5479 days) is light, unlike the
regridding step - runs in a few seconds in plain memory.

Usage:
    python aggregate_temporal.py
    (paths come from config.py)
"""
import numpy as np
import pandas as pd
import xarray as xr

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# --- Paths (from config.py) ---
ERA5_REGRID_PATH = str(config.ERA5_DAILY_REGRID)
CCI_PATH = str(config.CCI_DAILY)
MASK_PATH = str(config.VALID_FRACTION_MASK)

OUT_ERA5_MONTHLY = str(config.MONTHLY_DIR / "era5_monthly.nc")
OUT_CCI_MONTHLY = str(config.MONTHLY_DIR / "cci_monthly.nc")
OUT_ERA5_DEKAD = str(config.DEKAD_DIR / "era5_dekad.nc")
OUT_CCI_DEKAD = str(config.DEKAD_DIR / "cci_dekad.nc")


def dekad_start_dates(time_values: np.ndarray) -> pd.DatetimeIndex:
    """
    For each timestamp, return the start date of its dekad, following the
    agrometeorological convention: day 1-10 -> dekad 1 (starts day 1),
    day 11-20 -> dekad 2 (starts day 11), day 21-end of month -> dekad 3
    (starts day 21), regardless of month length.
    """
    d = pd.to_datetime(time_values)
    dekad_num = np.where(d.day <= 10, 1, np.where(d.day <= 20, 2, 3))
    start_day = np.where(dekad_num == 1, 1, np.where(dekad_num == 2, 11, 21))
    return pd.to_datetime({"year": d.year, "month": d.month, "day": start_day})


def aggregate_product(ds: xr.Dataset, mask: xr.DataArray, time_dim: str, label: str):
    print(f"\n--- {label} ---")
    print(f"Applying common mask (n={int(mask.sum())} valid cells)...")
    masked = ds.where(mask)

    print("Aggregating to monthly means...")
    monthly = masked.resample({time_dim: "1MS"}).mean(skipna=True)
    print(f"  {time_dim} periods: {monthly.sizes[time_dim]}")

    print("Aggregating to dekad means...")
    dekad_coord = dekad_start_dates(masked[time_dim].values)
    tmp_dim = f"{time_dim}_dekad"
    dekad = (
        masked.assign_coords({tmp_dim: (time_dim, dekad_coord)})
        .swap_dims({time_dim: tmp_dim})
        .groupby(tmp_dim)
        .mean(skipna=True)
        .rename({tmp_dim: time_dim})
    )
    print(f"  {time_dim} periods: {dekad.sizes[time_dim]}")

    agg_attrs = {
        "aggregation": "Simple arithmetic mean over valid days within each period",
        "mask_applied": "Common valid-pixel mask (era5-land & CCI intersection), n=1173 cells, from valid_data_fraction.nc (common_mask_full)",
    }
    monthly.attrs.update(agg_attrs)
    dekad.attrs.update({**agg_attrs, "dekad_convention": "day 1-10 = dekad 1, 11-20 = dekad 2, 21-end of month = dekad 3"})

    return monthly, dekad


def main() -> None:
    print("Loading data...")
    era5 = xr.open_dataset(ERA5_REGRID_PATH)
    cci = xr.open_dataset(CCI_PATH)
    mask_ds = xr.open_dataset(MASK_PATH)

    common_mask = mask_ds["common_mask_full"] > 0.5

    era5_monthly, era5_dekad = aggregate_product(era5, common_mask, time_dim="day", label="ERA5-Land (regridded)")
    cci_monthly, cci_dekad = aggregate_product(cci, common_mask, time_dim="time", label="CCI SM")

    print("\nSaving outputs...")
    encoding_era5 = {v: {"zlib": True, "complevel": 4} for v in era5_monthly.data_vars}
    encoding_cci = {v: {"zlib": True, "complevel": 4} for v in cci_monthly.data_vars}

    era5_monthly.to_netcdf(OUT_ERA5_MONTHLY, encoding=encoding_era5)
    print(f"  Saved: {OUT_ERA5_MONTHLY}")
    cci_monthly.to_netcdf(OUT_CCI_MONTHLY, encoding=encoding_cci)
    print(f"  Saved: {OUT_CCI_MONTHLY}")
    era5_dekad.to_netcdf(OUT_ERA5_DEKAD, encoding=encoding_era5)
    print(f"  Saved: {OUT_ERA5_DEKAD}")
    cci_dekad.to_netcdf(OUT_CCI_DEKAD, encoding=encoding_cci)
    print(f"  Saved: {OUT_CCI_DEKAD}")

    print("\nSummary:")
    print(f"  Monthly: t={era5_monthly.sizes['day']} (ERA5), t={cci_monthly.sizes['time']} (CCI)")
    print(f"  Dekad:   t={era5_dekad.sizes['day']} (ERA5), t={cci_dekad.sizes['time']} (CCI)")

    era5.close()
    cci.close()
    mask_ds.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
