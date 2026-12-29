"""
Figure of the study area and of the share of actual CCI observations, for the thesis (Section "Data and
preprocessing").

Two panels on the 0.25 deg grid:
  (a) the common valid-pixel mask (1173 pixels), coloured by the country assigned to each pixel in
      make_iberia_mask.py; Spain and Portugal are kept (1000 pixels), France, Algeria and Morocco are removed;
  (b) for the 1000 pixels of the Iberia mask, the fraction of days of 2010-2024 with an actual CCI observation
      (mean of the daily gapmask: 1 = observed, 0 = gap-filled). Pixels never observed are drawn in grey.

The fraction is computed from the daily gapmask, so it is exactly the fraction of observed days (the monthly
gapmask would weight all months equally, whatever their length).

The script also prints the numbers quoted in the thesis text: median observed fraction per pixel, pixels never
observed (per country), pixels observed less than half of the days, and the regional mean per year (simple mean
of the pixels).

Usage:  python python_scripts/03_masks_aggregation/plot_study_area_and_observed_fraction.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------- Configuration ----------------
OUTPUT_DIR = config.FIGURES_DIR / "masks"
OUTPUT_FILE = OUTPUT_DIR / "study_area_observed_fraction.png"
MAP_EXTENT = [-10.0, 5.0, 35.4, 44.3]   # lon_min, lon_max, lat_min, lat_max (deg)
COUNTRY_ORDER = ["Spain", "Portugal", "France", "Algeria", "Morocco"]
COUNTRY_COLOURS = ["#4daf4a", "#377eb8", "#d9d9d9", "#bdbdbd", "#969696"]
COUNTRY_LABELS = ["Spain (kept)", "Portugal (kept)", "France (removed)", "Algeria (removed)", "Morocco (removed)"]
NEVER_OBSERVED_COLOUR = "#8c8c8c"


def add_map_background(ax):
    """Coastlines, borders and extent shared by both panels."""
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.coastlines(resolution="10m", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.4, linestyle=":")
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gridlines.top_labels = False
    gridlines.right_labels = False


# ---------------- 1. Read the masks and the daily gapmask ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
iberia_mask = mask_file["iberia_mask"].values == 1
country = mask_file["country"].values.astype(str)
lat = mask_file["lat"].values
lon = mask_file["lon"].values

cci_daily = xr.open_dataset(config.CCI_DAILY)
gapmask = cci_daily["gapmask"]
print(f"Daily gapmask: {gapmask.sizes['time']} days, {str(gapmask.time.values[0])[:10]} "
      f"to {str(gapmask.time.values[-1])[:10]}")

# ---------------- 2. Observed fraction per pixel (fraction of days with an observation) ----------------
observed_fraction = gapmask.mean("time").values
observed_fraction = np.where(iberia_mask, observed_fraction, np.nan)

# ---------------- 3. Numbers for the text ----------------
values_in_mask = observed_fraction[iberia_mask]
print(f"\nPixels in the Iberia mask: {iberia_mask.sum()}")
print(f"Median observed fraction per pixel: {np.median(values_in_mask):.3f}")
never_observed = iberia_mask & (observed_fraction == 0)
print(f"Pixels never observed: {never_observed.sum()}")
for name in ["Spain", "Portugal"]:
    print(f"   {name}: {(never_observed & (country == name)).sum()}")
print(f"Pixels observed less than half of the days: {(values_in_mask < 0.5).sum()}")

print("\nRegional mean observed fraction per year (simple mean of the pixels):")
for year in range(2010, 2025):
    days_of_year = gapmask.sel(time=str(year))
    fraction_of_year = days_of_year.mean("time").values[iberia_mask]
    print(f"   {year}: {np.mean(fraction_of_year):.2f}")

# ---------------- 4. Figure ----------------
country_index = np.full(country.shape, np.nan)
for index, name in enumerate(COUNTRY_ORDER):
    country_index[country == name] = index

fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), subplot_kw={"projection": ccrs.PlateCarree()},
                         layout="constrained")

# (a) countries of the common mask
ax = axes[0]
add_map_background(ax)
ax.pcolormesh(lon, lat, country_index, cmap=ListedColormap(COUNTRY_COLOURS), vmin=-0.5,
              vmax=len(COUNTRY_ORDER) - 0.5, transform=ccrs.PlateCarree(), shading="nearest")
legend_patches = []
for colour, label in zip(COUNTRY_COLOURS, COUNTRY_LABELS):
    legend_patches.append(plt.Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor="none", label=label))
ax.legend(handles=legend_patches, loc="lower right", fontsize=8, framealpha=0.9)
ax.set_title(f"(a) Study mask: {iberia_mask.sum()} pixels kept of {np.isfinite(country_index).sum()} valid",
             fontsize=11)

# (b) observed fraction, with the never-observed pixels in grey
ax = axes[1]
add_map_background(ax)
never_observed_layer = np.where(never_observed, 1.0, np.nan)
ax.pcolormesh(lon, lat, never_observed_layer, cmap=ListedColormap([NEVER_OBSERVED_COLOUR]),
              transform=ccrs.PlateCarree(), shading="nearest")
observed_layer = np.where(never_observed, np.nan, observed_fraction)
mesh = ax.pcolormesh(lon, lat, observed_layer, cmap="viridis", vmin=0, vmax=1,
                     transform=ccrs.PlateCarree(), shading="nearest")
colourbar = fig.colorbar(mesh, ax=axes.tolist(), shrink=0.85, pad=0.02)
colourbar.set_label("fraction of days with a CCI observation, 2010-2024")
grey_patch = plt.Rectangle((0, 0), 1, 1, facecolor=NEVER_OBSERVED_COLOUR, edgecolor="none",
                           label=f"never observed ({never_observed.sum()} pixels)")
ax.legend(handles=[grey_patch], loc="lower right", fontsize=8, framealpha=0.9)
ax.set_title("(b) Observed fraction of CCI GAPFILLED", fontsize=11)

# No figure title (the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it); the projection is given in the caption

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
print(f"\nSaved: {OUTPUT_FILE}")

# ---------------- 5. Checks ----------------
assert iberia_mask.sum() == 1000, "The Iberia mask should have 1000 pixels"
assert np.all(np.isfinite(values_in_mask)), "Observed fraction missing in some pixel of the mask"
assert values_in_mask.min() >= 0 and values_in_mask.max() <= 1, "Observed fraction outside [0, 1]"
print("Checks passed.")
