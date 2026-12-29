"""
Diagnostic: per-pixel data validity fraction for ERA5-Land (regridded) and
CCI SM, on the shared 0.25 deg grid, to check whether "valid pixel" is truly
a static land/sea mask (100% or 0% of the time) or whether some pixels have
intermittent gaps (e.g. seasonally frozen soil in mountain areas).

This is a prerequisite step before defining a common valid-pixel mask to use
for both products in the ROCK PCA (and later analyses) - we want the same
physical pixels represented in both datasets, not just whatever each
product's own mask happens to include.

Outputs:
  - Console summary: how many pixels are always-valid, always-invalid, or
    intermittently valid, in each product.
  - A validity-fraction map (PNG) for ERA5-Land, CCI, and their intersection
    at a 100% threshold, with coastlines for geographic context.
  - A NetCDF file with the per-pixel validity fraction for both products,
    for later reuse when building the common mask.

Usage:
    python check_valid_data_mask.py
    (paths come from config.py)
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# --- Paths (from config.py) ---
ERA5_REGRID_PATH = str(config.ERA5_DAILY_REGRID)
CCI_PATH = str(config.CCI_DAILY)

OUTPUT_PNG = str(config.FIGURES_DIR / "valid_data_mask_check.png")
OUTPUT_NC = str(config.VALID_FRACTION_MASK)

# A pixel counts as "always valid" at this fraction (1.0 = valid every single day).
FULL_THRESHOLD = 1.0
PAD = 1.0  # degrees, map extent padding


def plot_panel(ax, lon, lat, values, title, extent, cmap="viridis", vmin=0, vmax=1):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.coastlines(resolution="10m", linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8)
    im = ax.pcolormesh(lon, lat, values, vmin=vmin, vmax=vmax, cmap=cmap,
                        shading="auto", transform=ccrs.PlateCarree(), zorder=1)
    ax.set_title(title, fontsize=11)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    return im


def summarize(name: str, valid_frac: xr.DataArray) -> None:
    vals = valid_frac.values
    total = vals.size
    always_valid = int(np.sum(vals >= FULL_THRESHOLD))
    always_invalid = int(np.sum(vals <= 0.0))
    intermittent = total - always_valid - always_invalid
    print(f"\n{name}: {total} total cells in the grid")
    print(f"  Always valid (100% of the time):    {always_valid}")
    print(f"  Always invalid (0% of the time):    {always_invalid}")
    print(f"  Intermittent (between 0% and 100%): {intermittent}")
    if intermittent > 0:
        interm_vals = vals[(vals > 0) & (vals < FULL_THRESHOLD)]
        print(f"    Validity range in those cells: {interm_vals.min()*100:.1f}% - {interm_vals.max()*100:.1f}%")


def main() -> None:
    print("Loading data...")
    era5 = xr.open_dataset(ERA5_REGRID_PATH)
    cci = xr.open_dataset(CCI_PATH)

    print("Computing per-pixel validity fraction across the full time series...")
    era5_valid_frac = era5["swvl1_daily_mean"].notnull().mean(dim="day")
    cci_valid_frac = cci["sm"].notnull().mean(dim="time")

    summarize("ERA5-Land (regridded)", era5_valid_frac)
    summarize("CCI SM", cci_valid_frac)

    # --- Common mask candidates at a few thresholds ---
    print("\nSize of the common mask (intersection) at different validity thresholds:")
    for thresh in [1.0, 0.95, 0.90]:
        common = (era5_valid_frac >= thresh) & (cci_valid_frac >= thresh)
        n_common = int(common.sum())
        print(f"  Threshold >= {thresh*100:.0f}%: n = {n_common} common cells")

    # --- Plot ---
    print("\nBuilding diagnostic plot...")
    common_full = ((era5_valid_frac >= FULL_THRESHOLD) & (cci_valid_frac >= FULL_THRESHOLD)).astype(float)

    lon = era5["lon"].values
    lat = era5["lat"].values
    extent = [lon.min() - PAD, lon.max() + PAD, lat.min() - PAD, lat.max() + PAD]

    fig = plt.figure(figsize=(18, 6))
    axes = [fig.add_subplot(1, 3, i, projection=ccrs.PlateCarree()) for i in (1, 2, 3)]

    im = plot_panel(axes[0], lon, lat, era5_valid_frac.values,
                     "ERA5-Land: fracción de días válidos", extent)
    plot_panel(axes[1], lon, lat, cci_valid_frac.values,
               "CCI SM: fracción de días válidos", extent)
    plot_panel(axes[2], lon, lat, common_full.values,
               f"Máscara común (válido {FULL_THRESHOLD*100:.0f}% en ambos)", extent, cmap="Greens")

    fig.suptitle("Chequeo de validez de datos por píxel (2010-2024)", fontsize=14)
    fig.colorbar(im, ax=axes[:2], orientation="horizontal", fraction=0.05, pad=0.12,
                 label="Fracción de días con dato válido")

    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PNG}")

    # --- Save the fractions for later reuse ---
    out_ds = xr.Dataset(
        {
            "era5_valid_fraction": era5_valid_frac,
            "cci_valid_fraction": cci_valid_frac,
            "common_mask_full": common_full,
        }
    )
    out_ds.to_netcdf(OUTPUT_NC)
    print(f"Saved: {OUTPUT_NC}")

    print("\nDone.")


if __name__ == "__main__":
    main()
