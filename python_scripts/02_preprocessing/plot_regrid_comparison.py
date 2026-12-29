"""
Visual sanity check for the ERA5-Land -> CCI regridding: plots the same date's
soil moisture map from three sources side by side, with coastlines/country
borders as geographic context:
    1) ERA5-Land, native 0.1 deg grid (before regridding)
    2) ERA5-Land, regridded onto the CCI 0.25 deg grid (after regridding)
    3) ESA CCI SM, native 0.25 deg grid

If the regridding worked correctly, panel 2 should have the same grid
footprint (same cell boundaries, same coarse "blockiness") as panel 3, while
panel 1 shows visibly finer spatial detail before coarsening.

Important: this checks GRID ALIGNMENT, not that the values match exactly.
ERA5-Land and CCI are two different products (different sensors/models) and
are not expected to report identical soil moisture values - we are only
confirming that the regridded ERA5-Land now sits on the same spatial grid as
CCI, not that the two products agree numerically.

Requires cartopy (pip install cartopy). The first run needs internet access
to download the Natural Earth coastline/border data; it is cached locally
afterwards.

Usage:
    python plot_regrid_comparison.py
    (paths come from config.py; edit PLOT_DATE below if needed)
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
ERA5_NATIVE_PATH = str(config.ERA5_DAILY)
ERA5_REGRID_PATH = str(config.ERA5_DAILY_REGRID)
CCI_PATH = str(config.CCI_DAILY)
OUTPUT_PNG = str(config.FIGURES_DIR / "regrid_comparison.png")

# Same sample date used in the regridding conservation check, for continuity.
PLOT_DATE = "2010-04-11"

# Soil-moisture-appropriate sequential colormap: dry (low) -> wet (high).
CMAP = "YlGnBu"

# Padding (degrees) added around the data bbox when setting the map extent.
PAD = 1.0


def plot_panel(ax, lon, lat, values, title, vmin, vmax, extent):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.coastlines(resolution="10m", linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2f7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f0", zorder=0)

    im = ax.pcolormesh(
        lon, lat, values, vmin=vmin, vmax=vmax, cmap=CMAP,
        shading="auto", transform=ccrs.PlateCarree(), zorder=1,
    )
    ax.set_title(title, fontsize=11)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    return im


def main() -> None:
    print("Loading data...")
    era5_native = xr.open_dataset(ERA5_NATIVE_PATH)
    era5_regrid = xr.open_dataset(ERA5_REGRID_PATH)
    cci = xr.open_dataset(CCI_PATH)

    native_map = era5_native["swvl1_daily_mean"].sel(day=PLOT_DATE, method="nearest")
    regrid_map = era5_regrid["swvl1_daily_mean"].sel(day=PLOT_DATE, method="nearest")
    cci_map = cci["sm"].sel(time=PLOT_DATE, method="nearest")

    print(f"ERA5-Land native shape:    {native_map.shape} (0.1 deg)")
    print(f"ERA5-Land regridded shape: {regrid_map.shape} (0.25 deg)")
    print(f"CCI native shape:          {cci_map.shape} (0.25 deg)")

    # Shared color scale across the three panels so they are visually comparable.
    vmin = float(np.nanmin([np.nanmin(native_map.values), np.nanmin(regrid_map.values), np.nanmin(cci_map.values)]))
    vmax = float(np.nanmax([np.nanmax(native_map.values), np.nanmax(regrid_map.values), np.nanmax(cci_map.values)]))

    lon_all = np.concatenate([native_map["longitude"].values, regrid_map["lon"].values, cci_map["lon"].values])
    lat_all = np.concatenate([native_map["latitude"].values, regrid_map["lat"].values, cci_map["lat"].values])
    extent = [lon_all.min() - PAD, lon_all.max() + PAD, lat_all.min() - PAD, lat_all.max() + PAD]

    fig = plt.figure(figsize=(18, 6))
    axes = [fig.add_subplot(1, 3, i, projection=ccrs.PlateCarree()) for i in (1, 2, 3)]

    im1 = plot_panel(
        axes[0], native_map["longitude"].values, native_map["latitude"].values, native_map.values,
        f"ERA5-Land native (0.1°)\n{native_map.shape[0]}x{native_map.shape[1]} cells", vmin, vmax, extent,
    )
    plot_panel(
        axes[1], regrid_map["lon"].values, regrid_map["lat"].values, regrid_map.values,
        f"ERA5-Land regridded (0.25°)\n{regrid_map.shape[0]}x{regrid_map.shape[1]} cells", vmin, vmax, extent,
    )
    plot_panel(
        axes[2], cci_map["lon"].values, cci_map["lat"].values, cci_map.values,
        f"CCI SM native (0.25°)\n{cci_map.shape[0]}x{cci_map.shape[1]} cells", vmin, vmax, extent,
    )

    fig.suptitle(f"Regridding visual check - {PLOT_DATE}", fontsize=14)
    fig.colorbar(im1, ax=axes, orientation="horizontal", fraction=0.05, pad=0.12,
                 label="Soil moisture (m3/m3)")

    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {OUTPUT_PNG}")
    print("Done.")


if __name__ == "__main__":
    main()
