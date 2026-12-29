"""
Figures of ROCK-PCA made for the thesis (all text in English).

  plot_common_modes           -> the leading components of ERA5-Land and CCI side by side: real part of the
                                 spatial pattern of each product and their time series overlaid.
  plot_component_vs_trend     -> one component of one product against the per-pixel trend: trend that the
                                 component contributes, observed trend, pixel-by-pixel scatter and time series.

Used by 04_rock_pca/plot_zanom_common_modes.py and 04_rock_pca/interpretacion_zanom.py.
Maps: Cartopy, PlateCarree projection, coastlines and borders, with a colorbar on every map.
"""
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

PRODUCT_COLOURS = {"ERA5-Land": "#257de0", "CCI": "#f47230"}
MAP_PAD = 0.3   # degrees around the grid


def _time_values(result):
    """Time coordinate of a ROCK-PCA result (ERA5-Land files call it 'day', CCI files 'time')."""
    if "day" in result.dims:
        return result["day"].values
    return result["time"].values


def _draw_map(fig, ax, lon, lat, grid_values, title, cmap, limit, colorbar_label):
    """One map on a PlateCarree axis with a symmetric colour scale (-limit, limit) and its colorbar."""
    ax.set_extent([lon.min() - MAP_PAD, lon.max() + MAP_PAD, lat.min() - MAP_PAD, lat.max() + MAP_PAD],
                  crs=ccrs.PlateCarree())
    mesh = ax.pcolormesh(lon, lat, grid_values, cmap=cmap, vmin=-limit, vmax=limit, shading="nearest",
                         transform=ccrs.PlateCarree())
    ax.coastlines(resolution="10m", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.6)
    gridlines = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.7")
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": 7}
    gridlines.ylabel_style = {"size": 7}
    ax.set_title(title, fontsize=9)
    colorbar = fig.colorbar(mesh, ax=ax, shrink=0.8)
    colorbar.set_label(colorbar_label, fontsize=8)
    colorbar.ax.tick_params(labelsize=7)


def _save(fig, path):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("figure saved:", path)


def plot_common_modes(result_era5, result_cci, valid, components, title, path, show_title=True):
    """
    One row per component k in `components`: real part of the spatial pattern of ERA5-Land and of CCI,
    and the real part of both time series overlaid. The correlations between the products (maps over
    the valid pixels and time series) are written in the title of the time-series panel.
    The sign of the components is not changed: the caller must check that the pairs correlate positively.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    lat = result_era5["lat"].values
    lon = result_era5["lon"].values
    results = {"ERA5-Land": result_era5, "CCI": result_cci}
    n_rows = len(components)

    fig = plt.figure(figsize=(14, 3.4 * n_rows), layout="constrained")
    grid = fig.add_gridspec(n_rows, 3, width_ratios=[1, 1, 1.6])
    for row in range(n_rows):
        k = components[row]
        # maps: real part of the spatial pattern, outside the mask in white
        for column, product in enumerate(results):
            result = results[product]
            pattern = np.where(valid, result["spatial_pattern"].values[k], np.nan)
            limit = np.nanpercentile(np.abs(pattern), 99)
            variance = result["explained_variance_pct"].values[k]
            ax = fig.add_subplot(grid[row, column], projection=ccrs.PlateCarree())
            _draw_map(fig, ax, lon, lat, pattern, f"{product} C{k} ({variance:.1f} %): Re(spatial pattern)",
                      "RdBu_r", limit, "Re(pattern) (dimensionless)")

        # correlations between the two products
        pattern_era5 = result_era5["spatial_pattern"].values[k][valid]
        pattern_cci = result_cci["spatial_pattern"].values[k][valid]
        r_maps = np.corrcoef(pattern_era5, pattern_cci)[0, 1]
        r_series = np.corrcoef(result_era5["pc_real"].values[k], result_cci["pc_real"].values[k])[0, 1]

        ax = fig.add_subplot(grid[row, 2])
        for product in results:
            result = results[product]
            ax.plot(_time_values(result), result["pc_real"].values[k], color=PRODUCT_COLOURS[product],
                    linewidth=1.2, label=product)
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.set_title(f"C{k} time series, real part (r maps = {r_maps:.2f}, r series = {r_series:.2f})",
                     fontsize=9)
        ax.set_ylabel("Re(PC) (dimensionless)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
        print(f"C{k}: correlation ERA5-Land vs CCI, maps {r_maps:+.2f}, time series {r_series:+.2f}")

    if show_title:
        fig.suptitle(title, fontsize=12)
    _save(fig, path)


def plot_component_vs_trend(lat, lon, valid, trend_component, trend_observed, time, pc_real, k,
                            variance_pct, product, trend_units, title, path, show_title=True):
    """
    2 x 2 figure for component k of one product:
      (a) map of the trend that component k contributes to each pixel;
      (b) map of the observed trend of each pixel (same colour scale as a);
      (c) scatter of (a) against (b), with their correlation;
      (d) real part of the time series of component k.
    trend_component and trend_observed have one value per valid pixel.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    r = np.corrcoef(trend_component, trend_observed)[0, 1]
    limit = np.nanpercentile(np.abs(np.concatenate([trend_component, trend_observed])), 99)
    map_component = np.full(valid.shape, np.nan)
    map_component[valid] = trend_component
    map_observed = np.full(valid.shape, np.nan)
    map_observed[valid] = trend_observed

    fig = plt.figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[0, 0], projection=ccrs.PlateCarree())
    _draw_map(fig, ax, lon, lat, map_component, f"(a) Trend contributed by C{k}", "BrBG", limit, trend_units)
    ax = fig.add_subplot(grid[0, 1], projection=ccrs.PlateCarree())
    _draw_map(fig, ax, lon, lat, map_observed, f"(b) Observed trend, {product}", "BrBG", limit, trend_units)

    ax = fig.add_subplot(grid[1, 0])
    ax.scatter(trend_component, trend_observed, s=6, color=PRODUCT_COLOURS.get(product, "#257de0"),
               alpha=0.6, linewidths=0)
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.axvline(0, color="0.6", linewidth=0.8)
    ax.set_xlabel(f"Trend contributed by C{k} ({trend_units})", fontsize=8)
    ax.set_ylabel(f"Observed trend ({trend_units})", fontsize=8)
    ax.set_title(f"(c) Pixel by pixel: r = {r:.2f} ({int(valid.sum())} pixels)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(grid[1, 1])
    ax.plot(time, pc_real, color=PRODUCT_COLOURS.get(product, "#257de0"), linewidth=1.2)
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.set_title(f"(d) {product} C{k} ({variance_pct:.1f} %): time series, real part", fontsize=9)
    ax.set_ylabel("Re(PC) (dimensionless)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)

    if show_title:
        fig.suptitle(title, fontsize=12)
    _save(fig, path)
