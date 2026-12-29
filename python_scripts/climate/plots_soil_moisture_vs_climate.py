"""
Figures of the STL of the E-OBS variables and of their comparison with soil moisture (scripts in
08_climate/04_stl/ and 08_climate/05_soil_moisture_vs_climate/): slope maps, scatter of slopes, regions,
regional trend curves, correlation maps, direction of the slopes and trend curves by soil moisture
cluster. matplotlib; cartopy only inside the map functions.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from climate.plots_common import draw_map_background
from stl_tools.plots import GRAY, INK, INK_MUTED, MAP_EXTENT, save_figure, style_axes, window_colors

PIXEL_COLOR = "#2a78d6"           # scatter: ordinary pixels
FLAGGED_PIXEL_COLOR = "#e34948"   # scatter: pixels far from every rain gauge


def plot_slope_maps_by_window(maps_by_window, limit, title, units, path, cmap="BrBG", flagged=None,
                              flagged_label=""):
    """
    One row of slope maps, one per trend window, all with the same colour scale [-limit, limit].
    maps_by_window: {window label: DataArray(lat, lon)}.
    flagged: optional 2D boolean (lat, lon); those pixels get a small black dot on every map.
    Projection: PlateCarree (regular lat/lon).
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    windows = list(maps_by_window)
    fig = plt.figure(figsize=(3.6 * len(windows) + 0.6, 3.2))
    grid = fig.add_gridspec(1, len(windows), wspace=0.08, top=0.97, bottom=0.12)

    image = None
    for col in range(len(windows)):
        slope = maps_by_window[windows[col]]
        lon_values = slope["lon"].values
        lat_values = slope["lat"].values
        ax = fig.add_subplot(grid[0, col], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        image = ax.pcolormesh(lon_values, lat_values, slope.values, cmap=cmap, vmin=-limit, vmax=limit,
                              shading="nearest", transform=projection)
        if flagged is not None:
            rows, columns = np.nonzero(flagged)
            ax.scatter(lon_values[columns], lat_values[rows], s=2.5, color="black", linewidths=0,
                       transform=projection)
        draw_map_background(ax, windows[col])

    colorbar = fig.colorbar(image, ax=fig.axes, orientation="horizontal", fraction=0.05, pad=0.06, shrink=0.5)
    colorbar.set_label(f"STL trend slope ({units})", fontsize=9, color=INK_MUTED)
    colorbar.ax.tick_params(labelsize=8, colors=INK_MUTED)

    subtitle = "Projection: PlateCarree (0.25° grid)"
    if flagged is not None:
        subtitle = f"{subtitle}. Black dots: {flagged_label}"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11, color=INK)
    return save_figure(fig, path)

def plot_slope_scatter(panels, x_label, y_label, title, path, legend_location="upper left", show_title=True):
    """
    Grid of scatter plots of two slope maps, pixel by pixel.
    panels: list of rows; each row is a list of dictionaries with keys "title", "x", "y" (1D arrays of
    the pixels kept) and "flagged" (1D boolean, same length; drawn in another colour).
    legend_location: where the legend goes in the first panel (a matplotlib location).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    n_rows = len(panels)
    n_cols = len(panels[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 4.0 * n_rows), squeeze=False)
    for row in range(n_rows):
        for col in range(n_cols):
            panel = panels[row][col]
            ax = axes[row, col]
            normal = ~panel["flagged"]
            ax.scatter(panel["x"][normal], panel["y"][normal], s=5, color=PIXEL_COLOR, linewidths=0,
                       label="other pixels")
            ax.scatter(panel["x"][panel["flagged"]], panel["y"][panel["flagged"]], s=7, color=FLAGGED_PIXEL_COLOR,
                       linewidths=0, label="far from rain gauges")
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.axvline(0.0, color=GRAY, lw=0.7)
            style_axes(ax, ylabel=y_label, title=panel["title"])
            ax.set_xlabel(x_label, color=INK_MUTED, fontsize=8)
            if row == 0 and col == 0:
                ax.legend(fontsize=7.5, frameon=False, loc=legend_location, labelcolor=INK_MUTED)
    if show_title:
        fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)

REGION_MAP_COLORS = {"south": "#eb6834", "mediterranean": "#1baf7a", "north": "#2a78d6"}


def plot_region_map(lat, lon, regions, title, path):
    """
    Map of the regions: one small map per region with its pixels coloured (regions may overlap).
    regions: {name: 2D boolean (lat, lon)}. Projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import ListedColormap

    projection = ccrs.PlateCarree()
    names = list(regions)
    fig = plt.figure(figsize=(3.8 * len(names), 3.2))
    grid = fig.add_gridspec(1, len(names), wspace=0.08, top=0.82, bottom=0.03)
    for col in range(len(names)):
        ax = fig.add_subplot(grid[0, col], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        field = np.where(regions[names[col]], 1.0, np.nan)
        ax.pcolormesh(lon, lat, field, cmap=ListedColormap([REGION_MAP_COLORS[names[col]]]), vmin=0.5, vmax=1.5,
                      shading="nearest", transform=projection)
        draw_map_background(ax, f"{names[col]} ({int(regions[names[col]].sum())} pixels)")
    fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid)", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_regional_trend_curves(time, rows, region_names, title, path):
    """
    Grid of regional mean curves: one column per region, one row per group of variables (each row with
    its own units and the same y range in all its panels).
    rows: list of dictionaries {"units": text, "lines": list of {"label", "color", "style", "curves"}},
    where "curves" is {region name: 1D array over `time`}.
    """
    n_rows = len(rows)
    n_cols = len(region_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 2.6 * n_rows), sharex=True, squeeze=False)
    for row in range(n_rows):
        all_values = []
        for line in rows[row]["lines"]:
            for region in region_names:
                all_values.append(line["curves"][region])
        low = float(np.nanmin(np.concatenate(all_values)))
        high = float(np.nanmax(np.concatenate(all_values)))
        margin = 0.08 * (high - low)
        for col in range(n_cols):
            ax = axes[row, col]
            for line in rows[row]["lines"]:
                ax.plot(time, line["curves"][region_names[col]], color=line["color"], ls=line["style"], lw=1.5,
                        label=line["label"])
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.set_ylim(low - margin, high + margin)
            panel_title = None
            if row == 0:
                panel_title = region_names[col]
            ylabel = None
            if col == 0:
                ylabel = rows[row]["units"]
            style_axes(ax, ylabel=ylabel, title=panel_title)
            if col == n_cols - 1:
                ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                          labelcolor=INK_MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)

def plot_correlation_grid(lat, lon, maps, title, path, flagged=None, flagged_columns=None, flagged_label=""):
    """
    Grid of maps of a correlation (scale -1 to 1): maps is {row label: {column label: 2D array}}.
    flagged (2D boolean) gets a small black dot on the columns listed in flagged_columns.
    Each panel title gives the median over its pixels. Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    row_labels = list(maps)
    column_labels = list(maps[row_labels[0]])
    fig = plt.figure(figsize=(4.2 * len(column_labels) + 0.6, 2.7 * len(row_labels) + 1.4))
    grid = fig.add_gridspec(len(row_labels), len(column_labels), wspace=0.08, hspace=0.3, top=0.85, bottom=0.14)
    image = None
    for row in range(len(row_labels)):
        for col in range(len(column_labels)):
            field = maps[row_labels[row]][column_labels[col]]
            ax = fig.add_subplot(grid[row, col], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            image = ax.pcolormesh(lon, lat, field, cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="nearest",
                                  transform=projection)
            if flagged is not None and column_labels[col] in flagged_columns:
                rows_flagged, columns_flagged = np.nonzero(flagged)
                ax.scatter(lon[columns_flagged], lat[rows_flagged], s=2.5, color="black", linewidths=0,
                           transform=projection)
            panel_title = f"{row_labels[row]} vs {column_labels[col]}\nmedian {np.nanmedian(field):+.2f}"
            draw_map_background(ax, panel_title, title_size=8.5)
    colorbar = fig.colorbar(image, ax=fig.axes, orientation="horizontal", fraction=0.03, pad=0.04, shrink=0.5)
    colorbar.set_label("correlation (1)", fontsize=9, color=INK_MUTED)
    colorbar.ax.tick_params(labelsize=8, colors=INK_MUTED)
    subtitle = "Projection: PlateCarree (0.25° grid)"
    if flagged is not None:
        subtitle = f"{subtitle}. Black dots: {flagged_label}"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11, color=INK)
    return save_figure(fig, path)

SIGN_CLASS_COLORS = {1: "#8c510a", 2: "#01665e", 3: "#2a78d6", 4: "#e34948", 5: "#c8c8c8"}


def plot_sign_agreement_maps(lat, lon, maps, class_labels, title, path, flagged=None, flagged_columns=None,
                             flagged_label="", show_title=True):
    """
    Grid of categorical maps of the direction of two slopes (classes 1-5 of climate/trends.py; 0 = no data).
    maps: {row label: {column label: 2D integer array}}; class_labels: {column label: {class: text}}
    (the text depends on the climate variable). Each panel lists the percentage of pixels in each class.
    Panel title: "<row> vs <column>", or only the column label when the row label is "".
    flagged (2D boolean) gets a small black dot on the columns listed in flagged_columns.
    Projection: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    projection = ccrs.PlateCarree()
    classes = [1, 2, 3, 4, 5]
    colors = []
    for k in classes:
        colors.append(SIGN_CLASS_COLORS[k])
    colour_map = ListedColormap(colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], colour_map.N)

    row_labels = list(maps)
    column_labels = list(maps[row_labels[0]])
    height = 3.1 * len(row_labels) + 1.0
    top = 0.86
    if len(row_labels) == 1:
        # a single row: less height, so that there is no empty band above and below the maps
        height = 3.2
        top = 0.80
    fig = plt.figure(figsize=(6.4 * len(column_labels), height))
    grid = fig.add_gridspec(len(row_labels), 2 * len(column_labels), width_ratios=[1.0, 0.55] * len(column_labels),
                            wspace=0.05, hspace=0.3, top=top, bottom=0.04)
    for row in range(len(row_labels)):
        for col in range(len(column_labels)):
            field = maps[row_labels[row]][column_labels[col]].astype(float)
            n_pixels = int((field > 0).sum())
            field[field == 0] = np.nan
            ax = fig.add_subplot(grid[row, 2 * col], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            ax.pcolormesh(lon, lat, field, cmap=colour_map, norm=norm, shading="nearest", transform=projection)
            if flagged is not None and column_labels[col] in flagged_columns:
                rows_flagged, columns_flagged = np.nonzero(flagged)
                ax.scatter(lon[columns_flagged], lat[rows_flagged], s=2.5, color="black", linewidths=0,
                           transform=projection)
            panel_title = f"{row_labels[row]} vs {column_labels[col]}"
            if row_labels[row] == "":
                panel_title = column_labels[col]     # a single row without label: the column says it all
            draw_map_background(ax, panel_title, title_size=9)

            ax_legend = fig.add_subplot(grid[row, 2 * col + 1])
            ax_legend.axis("off")
            handles = []
            for k in classes:
                count = int((field == k).sum())
                if k == 5 and count == 0:
                    continue
                share = 100.0 * count / n_pixels
                handles.append(Patch(color=SIGN_CLASS_COLORS[k],
                                     label=f"{class_labels[column_labels[col]][k]}: {share:.0f} %"))
            ax_legend.legend(handles=handles, loc="center left", fontsize=7.5, frameon=False, labelcolor=INK_MUTED,
                             title=f"{n_pixels} pixels", title_fontsize=7.5)
    subtitle = "Projection: PlateCarree (0.25° grid)"
    if flagged is not None:
        subtitle = f"{subtitle}. Black dots: {flagged_label}"
    if show_title:
        fig.suptitle(f"{title}\n{subtitle}", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_trend_curves_by_cluster(time, lat, lon, cluster_map, labels, columns, title, path, colors=None, show_title=True):
    """
    STL trend curves of several variables, with the pixels split by soil moisture clusters.
    cluster_map: 2D (lat, lon) map of the clusters (0 .. k-1, NaN outside the clustered pixels).
    labels: cluster of each clustered pixel (same order as the rows of every "curves" array).
    columns: list of {"title", "units", "curves": (n_pixels, n_months), "use": (n_pixels,) boolean},
             one column per variable; a pixel enters a panel only where "use" is True.
    Top: map of the clusters. Below: one row per cluster and one column per variable, with every pixel
    curve (thin, transparent) and the cluster mean (thick black, simple mean of the curves). The panels
    of a column share the vertical scale. Map projection: PlateCarree.
    colors: one colour per cluster (default: window_colors, the palette in order).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_clusters = int(np.nanmax(cluster_map)) + 1
    if colors is None:
        colors = window_colors(n_clusters)
    n_columns = len(columns)
    projection = ccrs.PlateCarree()

    fig = plt.figure(figsize=(4.2 * n_columns, 2.8 + 2.6 * n_clusters))
    grid = fig.add_gridspec(1 + n_clusters, n_columns, height_ratios=[1.0] + [1] * n_clusters,
                            hspace=0.45, wspace=0.28, top=0.91)

    # Top: map of the clusters (in the first column)
    ax = fig.add_subplot(grid[0, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, cluster_map, cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                  transform=projection)
    draw_map_background(ax, "Soil moisture clusters")
    for c in range(n_clusters):
        ax.plot([], [], marker="s", ls="", color=colors[c], label=f"cluster {c + 1}")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), labelcolor=INK_MUTED)

    # One row per cluster, one column per variable
    for col in range(n_columns):
        column = columns[col]
        used_curves = column["curves"][column["use"]]
        low, high = np.percentile(used_curves, [0.5, 99.5])     # same vertical scale for all clusters
        margin = 0.05 * (high - low)
        for c in range(n_clusters):
            ax = fig.add_subplot(grid[1 + c, col])
            members = column["curves"][(labels == c) & column["use"]]
            for curve in members:
                ax.plot(time, curve, color=colors[c], lw=0.4, alpha=0.08)
            ax.plot(time, members.mean(axis=0), color=INK, lw=2.0, label="cluster mean")
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.set_ylim(low - margin, high + margin)
            ylabel = None
            if col == 0:
                ylabel = f"cluster {c + 1}\n{column['units']}"
            else:
                ylabel = column["units"]
            style_axes(ax, ylabel=ylabel, title=f"{column['title']} ({len(members)} pixels)")
            if col == 0 and c == 0:
                ax.legend(fontsize=7, frameon=False, loc="upper right", labelcolor=INK_MUTED)
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_long_rain_by_cluster(lat, lon, cluster_map, rows, shaded_period, title, path):
    """
    Long precipitation series of each soil moisture cluster: one row per cluster, with the yearly values
    as bars and the STL trend as a line, and a map of the clusters on the left.
    cluster_map: 2D (lat, lon) map of the clusters (0 .. k-1, NaN elsewhere).
    rows: list (one per cluster) of {"label", "years", "annual" (bars), "time", "trend" (line),
          "trend_other" (dashed thin line, or None), "trend_other_label", "units"}.
    shaded_period: (first date, last date) drawn as a light band (the period of the soil moisture data).
    Map projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    import pandas as pd
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_clusters = len(rows)
    colors = window_colors(n_clusters)
    projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(16.0, 2.9 * n_clusters + 0.9))
    grid = fig.add_gridspec(n_clusters, 2, width_ratios=[1.0, 3.6], hspace=0.45, wspace=0.12, top=0.88)

    ax = fig.add_subplot(grid[:, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, cluster_map, cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                  transform=projection)
    draw_map_background(ax, "Soil moisture clusters")
    for c in range(n_clusters):
        ax.plot([], [], marker="s", ls="", color=colors[c], label=f"cluster {c + 1}")
    ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    low = None
    high = None
    for row in rows:
        values = np.concatenate([row["annual"], row["trend"]])
        if low is None or values.min() < low:
            low = values.min()
        if high is None or values.max() > high:
            high = values.max()
    margin = 0.05 * (high - low)

    for c in range(n_clusters):
        row = rows[c]
        ax = fig.add_subplot(grid[c, 1])
        ax.axvspan(pd.Timestamp(shaded_period[0]), pd.Timestamp(shaded_period[1]), color=GRAY, alpha=0.12, lw=0)
        bar_dates = []
        for year in row["years"]:
            bar_dates.append(pd.Timestamp(f"{year - 1}-10-01") + pd.Timedelta(days=182))   # middle of Oct-Sep
        ax.bar(bar_dates, row["annual"], width=300, color=colors[c], alpha=0.35,
               label="hydrological year (Oct-Sep), total")
        ax.plot(row["time"], row["trend"], color=colors[c], lw=1.6, label="STL trend (1 year)")
        if row["trend_other"] is not None:
            ax.plot(row["time"], row["trend_other"], color=INK, lw=0.8, ls="--", label=row["trend_other_label"])
        ax.axhline(0.0, color=GRAY, lw=0.7)
        ax.set_ylim(low - margin, high + margin)
        style_axes(ax, ylabel=row["units"], title=row["label"])
        if c == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=3, labelcolor=INK_MUTED)
    fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_long_series_by_cluster(lat, lon, cluster_map, panels, column_titles, shaded_period, title, path,
                                colors=None, show_title=True):
    """
    Long series of several variables for each soil moisture cluster: one row per cluster and one column
    per variable, with the yearly values as bars, the 1-year STL trend as a line and the 5-year STL trend
    as a dashed line; a map of the clusters on the left.
    panels[cluster][column]: {"units", "years", "annual", "time", "trend_1y", "trend_5y", "note"}.
    The panels of a column share the vertical scale. shaded_period: (first date, last date), light band.
    Map projection: PlateCarree.
    colors: one colour per cluster (default: window_colors, the palette in order).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    import pandas as pd
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_clusters = len(panels)
    n_columns = len(column_titles)
    if colors is None:
        colors = window_colors(n_clusters)
    projection = ccrs.PlateCarree()
    top = 0.88
    figure_height = 2.9 * n_clusters + 0.9
    if not show_title:
        top = 0.97
        figure_height = 2.9 * n_clusters + 0.3
    fig = plt.figure(figsize=(5.0 + 7.0 * n_columns, figure_height))
    width_ratios = [1.0]
    for col in range(n_columns):
        width_ratios.append(2.2)
    grid = fig.add_gridspec(n_clusters, n_columns + 1, width_ratios=width_ratios, hspace=0.5, wspace=0.18,
                            top=top)

    ax = fig.add_subplot(grid[:, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, cluster_map, cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                  transform=projection)
    draw_map_background(ax, "Soil moisture clusters")
    for c in range(n_clusters):
        ax.plot([], [], marker="s", ls="", color=colors[c], label=f"cluster {c + 1}")
    ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    for col in range(n_columns):
        low = None
        high = None
        for c in range(n_clusters):
            panel = panels[c][col]
            values = np.concatenate([panel["annual"], panel["trend_1y"]])
            if low is None or values.min() < low:
                low = values.min()
            if high is None or values.max() > high:
                high = values.max()
        margin = 0.05 * (high - low)
        for c in range(n_clusters):
            panel = panels[c][col]
            ax = fig.add_subplot(grid[c, col + 1])
            ax.axvspan(pd.Timestamp(shaded_period[0]), pd.Timestamp(shaded_period[1]), color=GRAY, alpha=0.12,
                       lw=0)
            bar_dates = []
            for year in panel["years"]:
                bar_dates.append(pd.Timestamp(f"{year - 1}-10-01") + pd.Timedelta(days=182))
            ax.bar(bar_dates, panel["annual"], width=300, color=colors[c], alpha=0.35,
                   label="hydrological year (Oct-Sep)")
            ax.plot(panel["time"], panel["trend_1y"], color=colors[c], lw=1.4, label="STL trend, 1 year")
            ax.plot(panel["time"], panel["trend_5y"], color=INK, lw=1.6, ls="--", label="STL trend, 5 years")
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.set_ylim(low - margin, high + margin)
            style_axes(ax, ylabel=panel["units"], title=f"cluster {c + 1}: {column_titles[col]} {panel['note']}")
            if c == 0 and col == 0:
                ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=3, labelcolor=INK_MUTED)
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)
