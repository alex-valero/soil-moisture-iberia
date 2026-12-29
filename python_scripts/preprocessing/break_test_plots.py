"""
Figures of the break test of CCI against ERA5-Land (02_preprocessing/run_break_test_cci_vs_era5.py):
a table of the results by Ward cluster, maps of the result and of the level change by tested date, and
the percentage of pixels with a break. matplotlib; cartopy only inside the map functions.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from climate.plots_common import draw_map_background
from preprocessing.homogeneity import RESULT_CLASS_NAMES
from stl_tools.plots import GRAY, INK, INK_MUTED, MAP_EXTENT, save_figure, style_axes, window_colors

# One colour per result class, in the order of RESULT_CLASS_NAMES
RESULT_CLASS_COLORS = ["#9e9e9e", "#f0f0f0", "#2a78d6", "#eda100", "#c62828"]


def class_colormap():
    """Colour map and norm that give each result class (0 to 4) its colour."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_classes = len(RESULT_CLASS_NAMES)
    colormap = ListedColormap(RESULT_CLASS_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, n_classes + 0.5), n_classes)
    return colormap, norm


def plot_cluster_summary(row_labels, dates, classes, level_changes, lat, lon, cluster_maps, title, path,
                         show_title=True):
    """
    Table of the results by cluster: one row per series (cluster and version), one column per tested date.
    Cell colour = result class; number in the cell = level change (median difference after minus before)
    in 10^-3 m3/m3. On the right, the maps of the clusters of each product.
    classes, level_changes: (n_rows, n_dates). cluster_maps: {map title: 2D map of cluster numbers 0, 1, 2},
    or None to draw only the table. show_title=False leaves out the title (thesis figures).
    Map projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_rows = len(row_labels)
    n_dates = len(dates)
    projection = ccrs.PlateCarree()
    if cluster_maps is None:
        fig = plt.figure(figsize=(14, 0.42 * n_rows + 1.6))
        grid = fig.add_gridspec(1, 1, top=0.86, bottom=0.2, left=0.2, right=0.98)
    else:
        fig = plt.figure(figsize=(19, 0.42 * n_rows + 3.2))
        grid = fig.add_gridspec(2, 2, width_ratios=[3.6, 1.0], hspace=0.25, wspace=0.08, top=0.86, bottom=0.12)

    # 1. The table
    ax = fig.add_subplot(grid[:, 0])
    colormap, norm = class_colormap()
    ax.imshow(classes, cmap=colormap, norm=norm, aspect="auto")
    for row in range(n_rows):
        for col in range(n_dates):
            if np.isfinite(level_changes[row, col]):
                text_color = INK
                if classes[row, col] in [2, 4]:
                    text_color = "white"
                ax.text(col, row, f"{1000 * level_changes[row, col]:+.1f}", ha="center", va="center",
                        fontsize=7.5, color=text_color)
    ax.set_xticks(range(n_dates))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8, color=INK)
    for row in range(n_rows + 1):
        ax.axhline(row - 0.5, color="white", lw=1.0)
    for col in range(n_dates + 1):
        ax.axvline(col - 0.5, color="white", lw=1.0)
    ax.tick_params(length=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    handles = []
    for i in range(len(RESULT_CLASS_NAMES)):
        handles.append(plt.Rectangle((0, 0), 1, 1, color=RESULT_CLASS_COLORS[i], label=RESULT_CLASS_NAMES[i]))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=5, fontsize=8, frameon=False,
              labelcolor=INK_MUTED)
    ax.set_xlabel("Tested date (number in the cell: level change after minus before, 10⁻³ m³ m⁻³)",
                  fontsize=8, color=INK_MUTED)

    # 2. The cluster maps
    if cluster_maps is None:
        if show_title:
            fig.suptitle(title, fontsize=11, color=INK, x=0.05, ha="left")
        return save_figure(fig, path)
    colors = window_colors(3)
    map_titles = list(cluster_maps)
    for i in range(len(map_titles)):
        map_ax = fig.add_subplot(grid[i, 1], projection=projection)
        map_ax.set_extent(MAP_EXTENT, crs=projection)
        map_ax.pcolormesh(lon, lat, cluster_maps[map_titles[i]], cmap=ListedColormap(colors),
                          norm=BoundaryNorm(np.arange(-0.5, 3.5), 3), shading="nearest", transform=projection)
        draw_map_background(map_ax, map_titles[i], title_size=8)
        for c in range(3):
            map_ax.plot([], [], marker="s", ls="", color=colors[c], label=f"cluster {c + 1}")
        map_ax.legend(fontsize=6.5, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK, x=0.05, ha="left")
    return save_figure(fig, path)


def plot_class_maps(lat, lon, dates, class_maps, flagged, flagged_label, title, path, show_title=True):
    """
    One map per tested date with the result class of each pixel. flagged: 2D boolean (lat, lon) drawn as
    small black dots (e.g. CCI pixels without observations). show_title=False leaves out the title and the
    space above the maps (thesis figures). Map projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    n_cols = 4
    n_rows = int(np.ceil((len(dates) + 1) / n_cols))
    top = 0.88
    extra_height = 1.0
    if not show_title:
        top = 0.97
        extra_height = 0.3
    fig = plt.figure(figsize=(4.4 * n_cols, 2.6 * n_rows + extra_height))
    grid = fig.add_gridspec(n_rows, n_cols, hspace=0.12, wspace=0.06, top=top, bottom=0.02)
    colormap, norm = class_colormap()
    for i in range(len(dates)):
        ax = fig.add_subplot(grid[i // n_cols, i % n_cols], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, class_maps[i], cmap=colormap, norm=norm, shading="nearest", transform=projection)
        ax.scatter(lon_2d[flagged], lat_2d[flagged], s=1.2, color=INK, transform=projection)
        draw_map_background(ax, dates[i])

    # Legend in the first free panel
    legend_ax = fig.add_subplot(grid[len(dates) // n_cols, len(dates) % n_cols])
    legend_ax.axis("off")
    handles = []
    for i in range(len(RESULT_CLASS_NAMES)):
        handles.append(plt.Rectangle((0, 0), 1, 1, color=RESULT_CLASS_COLORS[i], label=RESULT_CLASS_NAMES[i]))
    handles.append(plt.Line2D([0], [0], marker="o", ls="", color=INK, markersize=3, label=flagged_label))
    legend_ax.legend(handles=handles, loc="center left", fontsize=9, frameon=False, labelcolor=INK)

    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_level_change_maps(lat, lon, dates, change_maps, flagged, flagged_label, limit, title, path):
    """
    One map per tested date with the level change (median difference after minus before) of the pixels
    with a level break; the rest in light grey (tested, no level break) or dark grey (not tested).
    change_maps: list (one per date) of pairs (change map, tested map): the change map has NaN where there
    is no level break; the tested map is 1 where the pixel was tested and 0 where not.
    Symmetric colour scale [-limit, limit], m3/m3.
    Map projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import ListedColormap

    projection = ccrs.PlateCarree()
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    n_cols = 4
    n_rows = int(np.ceil(len(dates) / n_cols))
    fig = plt.figure(figsize=(4.4 * n_cols + 0.8, 2.6 * n_rows + 1.2))
    grid = fig.add_gridspec(n_rows, n_cols, hspace=0.12, wspace=0.06, top=0.88, bottom=0.02)
    background = ListedColormap([RESULT_CLASS_COLORS[0], RESULT_CLASS_COLORS[1]])
    mesh = None
    for i in range(len(dates)):
        change_map, tested_map = change_maps[i]
        ax = fig.add_subplot(grid[i // n_cols, i % n_cols], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, tested_map, cmap=background, vmin=0, vmax=1, shading="nearest",
                      transform=projection)
        mesh = ax.pcolormesh(lon, lat, change_map, cmap="RdBu", vmin=-limit, vmax=limit, shading="nearest",
                             transform=projection)
        ax.scatter(lon_2d[flagged], lat_2d[flagged], s=1.2, color=INK, transform=projection)
        draw_map_background(ax, dates[i])
    colorbar = fig.colorbar(mesh, ax=fig.axes, shrink=0.5, pad=0.02, extend="both")
    colorbar.set_label("level change of CCI relative to ERA5-Land (m³ m⁻³)", color=INK_MUTED, fontsize=9)
    fig.suptitle(f"{title}\nLight grey: tested, no level break; dark grey: not tested; black dots: "
                 f"{flagged_label}. Map projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_break_percentages(dates, panels, expected_percent, note, title, path):
    """
    Percentage of tested pixels with a break, by tested date: one panel per (break type, clustering),
    one bar per cluster. A dashed line marks the percentage expected by chance (expected_percent).
    panels: list of rows; each row a list of {"title", "bars": [{"label", "values"}]}.
    """
    n_rows = len(panels)
    n_cols = len(panels[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.5 * n_cols, 3.4 * n_rows + 1.0), squeeze=False,
                             sharey=True)
    positions = np.arange(len(dates))
    for row in range(n_rows):
        for col in range(n_cols):
            ax = axes[row, col]
            panel = panels[row][col]
            n_bars = len(panel["bars"])
            colors = window_colors(n_bars)
            width = 0.8 / n_bars
            for b in range(n_bars):
                bar = panel["bars"][b]
                ax.bar(positions - 0.4 + width * (b + 0.5), bar["values"], width=width, color=colors[b],
                       label=bar["label"])
            ax.axhline(expected_percent, color=INK, lw=1.0, ls="--",
                       label=f"{expected_percent:g} % expected by chance")
            ax.set_xticks(positions)
            ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=8)
            ylabel = None
            if col == 0:
                ylabel = "% of tested pixels"
            style_axes(ax, ylabel=ylabel, title=panel["title"])
            ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED, loc="upper left")
    fig.text(0.01, 0.005, note, fontsize=8, color=INK_MUTED, ha="left", va="bottom", wrap=True)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return save_figure(fig, path)


def plot_difference_by_group(time, rows, dates, path, ylabel):
    """
    Yearly mean (calendar years) of the difference between two products, one panel per group, without a title
    (thesis figure). Each panel has two lines, one per clustering (solid and dashed), in the colour of the
    group. Vertical dotted lines: dates (list of "YYYY-MM"), labelled at the top of the first panel.
    rows: list of {"title", "color", "lines": [{"label", "values" (n_months,), "style"}]}.
    """
    from preprocessing.homogeneity import calendar_year_means

    import pandas as pd

    times = pd.DatetimeIndex(time)
    years = times.year.values
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.3 * n_rows + 0.4), sharex=True, sharey=True,
                             squeeze=False)
    for r in range(n_rows):
        ax = axes[r, 0]
        row = rows[r]
        for line in row["lines"]:
            unique_years, yearly = calendar_year_means(line["values"], years)
            step_x = []
            step_y = []
            for i in range(len(unique_years)):
                step_x.extend([pd.Timestamp(f"{unique_years[i]}-01-01"), pd.Timestamp(f"{unique_years[i]}-12-31")])
                step_y.extend([yearly[i], yearly[i]])
            ax.plot(step_x, step_y, color=row["color"], lw=1.8, ls=line["style"], label=line["label"])
        ax.axhline(0.0, color=GRAY, lw=0.7)
        for date in dates:
            ax.axvline(pd.Timestamp(date + "-01"), color=INK_MUTED, lw=0.7, ls=":")
            if r == 0:
                ax.text(pd.Timestamp(date + "-01"), 1.02, date, transform=ax.get_xaxis_transform(), rotation=90,
                        fontsize=6.5, color=INK_MUTED, ha="center", va="bottom")
        style_axes(ax, ylabel=ylabel)
        ax.text(0.01, 0.95, row["title"], transform=ax.transAxes, fontsize=9, color=INK, ha="left", va="top")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED, loc="lower left")
    fig.tight_layout()
    return save_figure(fig, path)
