"""
Figures of the checks of E-OBS precipitation (scripts in 08_climate/03_eobs_checks/): comparison with
ERA5-Land, distance to the nearest rain gauge and agreement by distance. matplotlib; cartopy only inside
the map functions.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from climate.plots_common import draw_map_background
from stl_tools.plots import GRAY, INK, INK_MUTED, MAP_EXTENT, add_legend, save_figure, style_axes

PRECIPITATION_COLORS = {"E-OBS": "#1baf7a", "ERA5-Land": "#d95f02"}
REGION_COLORS = {"Spain": "#2a78d6", "Portugal": "#e34948"}


def plot_annual_series(years, annual_by_region, ratio_by_region, title, path):
    """
    Top: one panel per region with the regional mean of the annual precipitation of each product.
    Bottom: ratio E-OBS / ERA5-Land of those regional means, one line per region.
    annual_by_region[region][product] and ratio_by_region[region] are 1D arrays over `years`.
    """
    regions = list(annual_by_region)
    fig = plt.figure(figsize=(5.0 * len(regions), 6.6))
    grid = fig.add_gridspec(2, len(regions), hspace=0.45, wspace=0.25, top=0.86, bottom=0.08)

    for column in range(len(regions)):
        region = regions[column]
        ax = fig.add_subplot(grid[0, column])
        for product in annual_by_region[region]:
            ax.plot(years, annual_by_region[region][product], marker="o", ms=3, lw=1.4,
                    color=PRECIPITATION_COLORS[product], label=product)
        style_axes(ax, ylabel="precipitation (mm per year)", title=region)
        add_legend(ax)

    ax = fig.add_subplot(grid[1, :])
    for region in regions:
        ax.plot(years, ratio_by_region[region], marker="o", ms=3, lw=1.4, color=REGION_COLORS[region],
                label=region)
    ax.axhline(1.0, color=GRAY, lw=0.8, ls="--")
    style_axes(ax, ylabel="E-OBS / ERA5-Land", title="Ratio of the regional means, E-OBS / ERA5-Land")
    add_legend(ax)
    ax.set_xticks(years)

    fig.suptitle(title, fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_mean_annual_maps(lat, lon, mean_annual_by_product, ratio, title, path):
    """
    Maps of the mean annual precipitation of each product (same colour scale) and of the ratio
    E-OBS / ERA5-Land (diverging scale centred on 1). Fields are 2D (lat, lon), NaN outside the
    pixels compared. Projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    products = list(mean_annual_by_product)
    all_values = []
    for product in products:
        all_values.append(mean_annual_by_product[product])
    upper = float(np.nanpercentile(np.stack(all_values), 99))

    fig = plt.figure(figsize=(15.0, 3.6))
    grid = fig.add_gridspec(1, len(products) + 1, wspace=0.08, top=0.8, bottom=0.05)
    panels = []
    for column in range(len(products)):
        panels.append((products[column], mean_annual_by_product[products[column]]))
    panels.append(("E-OBS / ERA5-Land", ratio))

    for column in range(len(panels)):
        name, field = panels[column]
        ax = fig.add_subplot(grid[0, column], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        if column < len(products):
            image = ax.pcolormesh(lon, lat, field, cmap="YlGnBu", vmin=0.0, vmax=upper,
                                  shading="nearest", transform=projection)
            label = "precipitation (mm per year)"
            panel_title = f"{name}: mean annual precipitation\nmean over the pixels {np.nanmean(field):.0f} mm"
        else:
            norm = TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=1.5)
            image = ax.pcolormesh(lon, lat, field, cmap="BrBG", norm=norm, shading="nearest",
                                  transform=projection)
            label = "ratio (1 = same precipitation)"
            panel_title = f"{name}\nmedian over the pixels {np.nanmedian(field):.2f}"
        ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
        ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
        ax.set_title(panel_title, fontsize=9, color=INK, loc="left")
        colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        colorbar.set_label(label, fontsize=8, color=INK_MUTED)
        colorbar.ax.tick_params(labelsize=7, colors=INK_MUTED)

    fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid)", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_station_distance_maps(lat, lon, distance_by_year, stations_by_year, max_km, title, path):
    """
    One small map per year: each pixel coloured by the distance (km) to the nearest active station,
    and the active stations as dots. Same colour scale in every year. distance_by_year[year] is a
    2D map (NaN outside the mask); stations_by_year[year] is (lat array, lon array).
    Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    years = list(distance_by_year)
    n_columns = 5
    n_rows = int(np.ceil(len(years) / n_columns))
    fig_height = 2.25 * n_rows + 1.5
    fig = plt.figure(figsize=(3.6 * n_columns, fig_height))
    grid = fig.add_gridspec(n_rows, n_columns, wspace=0.05, hspace=0.2,
                            top=1 - 0.8 / fig_height, bottom=0.9 / fig_height)
    image = None
    for k in range(len(years)):
        year = years[k]
        ax = fig.add_subplot(grid[k // n_columns, k % n_columns], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        image = ax.pcolormesh(lon, lat, distance_by_year[year], cmap="YlOrRd", vmin=0.0, vmax=max_km,
                              shading="nearest", transform=projection)
        station_lat, station_lon = stations_by_year[year]
        ax.scatter(station_lon, station_lat, s=0.6, color=INK, linewidths=0, transform=projection)
        draw_map_background(ax, f"{year}: {len(station_lat)} stations")

    colorbar_axes = fig.add_axes([0.3, 0.4 / fig_height, 0.4, 0.012])
    colorbar = fig.colorbar(image, cax=colorbar_axes, orientation="horizontal", extend="max")
    colorbar.set_label("distance from the pixel centre to the nearest active station (km)", fontsize=9,
                       color=INK_MUTED)
    colorbar.ax.tick_params(labelsize=8, colors=INK_MUTED)
    fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid; dots: active stations)", fontsize=11,
                 color=INK)
    return save_figure(fig, path)


def plot_station_distance_summary(years, median_by_region, p90_by_region, lat, lon, change, change_title,
                                  title, path, show_title=True):
    """
    Top: median (solid) and 90th percentile (dashed) of the distance to the nearest station, per year
    and region. Bottom: map of the change of that distance between two years (km; positive = the
    nearest station is farther away). Projection of the map: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(11.0, 9.0))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.4], hspace=0.3, top=0.9, bottom=0.06)

    ax = fig.add_subplot(grid[0])
    for region in median_by_region:
        ax.plot(years, median_by_region[region], marker="o", ms=3, lw=1.4, color=REGION_COLORS[region],
                label=f"{region}, median")
        ax.plot(years, p90_by_region[region], marker="o", ms=3, lw=1.2, ls="--",
                color=REGION_COLORS[region], label=f"{region}, 90th percentile")
    style_axes(ax, ylabel="distance to the nearest station (km)",
               title="Distance from each pixel to the nearest active station, per country")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left", labelcolor=INK_MUTED)
    ax.set_xticks(years)
    ax.set_ylim(0, 1.3 * np.nanmax(np.concatenate(list(p90_by_region.values()))))

    ax = fig.add_subplot(grid[1], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    limit = float(np.nanpercentile(np.abs(change), 99))
    if limit == 0:
        limit = 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    image = ax.pcolormesh(lon, lat, change, cmap="RdBu_r", norm=norm, shading="nearest",
                          transform=projection)
    draw_map_background(ax, change_title, title_size=10)
    colorbar = fig.colorbar(image, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    colorbar.set_label("change of the distance (km; > 0 = farther)", fontsize=9, color=INK_MUTED)
    colorbar.ax.tick_params(labelsize=8, colors=INK_MUTED)

    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree (0.25° grid)", fontsize=11, color=INK)
    return save_figure(fig, path)


GROUP_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#e34948"]   # Spain, Portugal near, far, very far


def plot_ratio_by_group(years, ratio_by_group, title, path, show_title=True):
    """Regional mean of the annual ratio E-OBS / ERA5-Land, one line per group of pixels.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    names = list(ratio_by_group)
    for k in range(len(names)):
        ax.plot(years, ratio_by_group[names[k]], marker="o", ms=3, lw=1.4, color=GROUP_COLORS[k],
                label=names[k])
    ax.axhline(1.0, color=GRAY, lw=0.8, ls="--")
    style_axes(ax, ylabel="E-OBS / ERA5-Land", title="Annual precipitation ratio, mean over each group")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2, labelcolor=INK_MUTED)
    ax.set_xticks(years)
    if show_title:
        fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_ratio_change_by_distance(class_names, values_by_class, title, path):
    """
    Box plot of the change of the annual ratio E-OBS / ERA5-Land of each pixel-year with respect to
    the same pixel in 2010, grouped by the distance to the nearest station in that year.
    values_by_class: list of 1D arrays (one per class).
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = []
    for k in range(len(class_names)):
        labels.append(f"{class_names[k]}\n(n = {len(values_by_class[k])})")
    ax.boxplot(values_by_class, labels=labels, widths=0.5, showfliers=True,
               flierprops={"markersize": 2, "markeredgecolor": GRAY},
               medianprops={"color": INK}, boxprops={"color": INK_MUTED},
               whiskerprops={"color": INK_MUTED}, capprops={"color": INK_MUTED})
    ax.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    style_axes(ax, ylabel="ratio in the year − ratio in 2010",
               title="Change of the E-OBS / ERA5-Land ratio since 2010, by distance in that year")
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_correlation_maps(lat, lon, pearson, spearman, mean_distance, is_portugal, title, path):
    """
    Maps of the Pearson and Spearman correlation (monthly anomalies) and a scatter of the Pearson
    correlation against the mean distance to the nearest station. Projection of the maps: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(15.0, 4.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.8], wspace=0.15, top=0.8, bottom=0.12)
    lower = float(np.nanpercentile(np.concatenate([pearson[np.isfinite(pearson)],
                                                   spearman[np.isfinite(spearman)]]), 1))
    panels = [("Pearson", pearson), ("Spearman", spearman)]
    for column in range(2):
        name, field = panels[column]
        ax = fig.add_subplot(grid[0, column], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        image = ax.pcolormesh(lon, lat, field, cmap="viridis", vmin=lower, vmax=1.0, shading="nearest",
                              transform=projection)
        draw_map_background(ax, f"{name} correlation\nmedian over the pixels {np.nanmedian(field):.2f}")
        colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        colorbar.set_label("correlation of the monthly anomalies (1)", fontsize=8, color=INK_MUTED)
        colorbar.ax.tick_params(labelsize=7, colors=INK_MUTED)

    ax = fig.add_subplot(grid[0, 2])
    valid = np.isfinite(pearson)
    ax.scatter(mean_distance[valid & ~is_portugal], pearson[valid & ~is_portugal], s=4, color=GROUP_COLORS[0],
               label="Spain", linewidths=0)
    ax.scatter(mean_distance[valid & is_portugal], pearson[valid & is_portugal], s=6, color=GROUP_COLORS[3],
               label="Portugal", linewidths=0)
    style_axes(ax, ylabel="Pearson correlation (1)", title="Correlation vs distance")
    ax.set_xlabel("mean distance to the nearest station 2011-2024 (km)", color=INK_MUTED, fontsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", labelcolor=INK_MUTED)

    fig.suptitle(f"{title}\nMap projection: PlateCarree (0.25° grid)", fontsize=11, color=INK)
    return save_figure(fig, path)
