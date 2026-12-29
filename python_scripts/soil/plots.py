"""
Figures for hypothesis H4 (soil type): STL trend curves split by soil texture terciles inside each soil
moisture cluster. matplotlib; cartopy only inside the map panels.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from climate.plots_common import draw_map_background
from stl_tools.plots import GRAY, INK, INK_MUTED, MAP_EXTENT, save_figure, style_axes, window_colors

# Terciles: from light (lowest third) to dark (highest third)
TERCILE_COLORS = ["#6baed6", "#2171b5", "#08306b"]
TERCILE_NAMES = ["lowest third", "middle third", "highest third"]


def plot_trend_by_texture_tercile(time, lat, lon, cluster_map, tercile_map, fraction_map, labels,
                                  terciles, fraction_values, fraction_name, columns, title, path,
                                  cluster_colors=None, show_title=True):
    """
    STL trend curves by soil texture tercile, inside each soil moisture cluster.

    cluster_map, tercile_map, fraction_map: 2D (lat, lon) maps (NaN outside the clustered pixels) of
        the cluster (0 .. k-1), the tercile inside its cluster (0, 1, 2) and the fraction (%).
    labels, terciles, fraction_values: cluster, tercile and fraction of each clustered pixel (same order
        as the rows of every "curves" array).
    columns: list of {"title", "units", "curves": (n_pixels, n_months), "use": (n_pixels,) boolean}.

    Top: maps of the clusters, of the terciles and of the fraction. Below: one row per cluster and one
    column per variable, with the mean curve of each tercile (simple mean of its pixels). The panels of
    a column share the vertical scale. Map projection: PlateCarree.
    cluster_colors: one colour per cluster on the map (default: window_colors, the palette in order).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_clusters = int(np.nanmax(cluster_map)) + 1
    if cluster_colors is None:
        cluster_colors = window_colors(n_clusters)
    n_columns = len(columns)
    projection = ccrs.PlateCarree()

    fig = plt.figure(figsize=(13.5, 3.0 + 2.7 * n_clusters))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.7 * n_clusters / 2.6], hspace=0.08, top=0.92,
                             bottom=0.05)
    map_grid = outer[0].subgridspec(1, 3, wspace=0.35)
    curve_grid = outer[1].subgridspec(n_clusters, n_columns, hspace=0.55, wspace=0.22)

    # ---- maps ----
    ax = fig.add_subplot(map_grid[0, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, cluster_map, cmap=ListedColormap(cluster_colors),
                  norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                  transform=projection)
    draw_map_background(ax, "Soil moisture clusters")
    for c in range(n_clusters):
        ax.plot([], [], marker="s", ls="", color=cluster_colors[c], label=f"cluster {c + 1}")
    ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    ax = fig.add_subplot(map_grid[0, 1], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, tercile_map, cmap=ListedColormap(TERCILE_COLORS),
                  norm=BoundaryNorm(np.arange(-0.5, 3.5), 3), shading="nearest", transform=projection)
    draw_map_background(ax, f"{fraction_name.capitalize()} terciles (inside each cluster)")
    for t in range(3):
        ax.plot([], [], marker="s", ls="", color=TERCILE_COLORS[t], label=TERCILE_NAMES[t])
    ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    ax = fig.add_subplot(map_grid[0, 2], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    mesh = ax.pcolormesh(lon, lat, fraction_map, cmap="YlOrBr", shading="nearest", transform=projection)
    draw_map_background(ax, f"{fraction_name.capitalize()}, 0-5 cm (SoilGrids 2.0)")
    colorbar = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.03)
    colorbar.set_label("%", color=INK_MUTED)

    # ---- curves: one row per cluster, one column per variable ----
    for col in range(n_columns):
        column = columns[col]
        # mean curve of every (cluster, tercile), to fix a common vertical scale for the column
        means = {}
        for c in range(n_clusters):
            for t in range(3):
                members = column["curves"][(labels == c) & (terciles == t) & column["use"]]
                means[(c, t)] = (members.mean(axis=0), len(members))
        all_means = []
        for key in means:
            all_means.append(means[key][0])
        low = np.min(all_means)
        high = np.max(all_means)
        margin = 0.08 * (high - low)

        for c in range(n_clusters):
            ax = fig.add_subplot(curve_grid[c, col])
            in_cluster = labels == c
            for t in range(3):
                in_tercile = in_cluster & (terciles == t)
                mean_curve, n_pixels = means[(c, t)]
                range_low = np.min(fraction_values[in_tercile])
                range_high = np.max(fraction_values[in_tercile])
                ax.plot(time, mean_curve, color=TERCILE_COLORS[t], lw=1.8,
                        label=f"{range_low:.0f}-{range_high:.0f} % ({n_pixels} px)")
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.set_ylim(low - margin, high + margin)
            ylabel = column["units"]
            if col == 0:
                ylabel = f"cluster {c + 1}\n{column['units']}"
            style_axes(ax, ylabel=ylabel, title=column["title"])
            ax.legend(fontsize=7, frameon=False, loc="best", labelcolor=INK_MUTED,
                      title=f"{fraction_name} tercile", title_fontsize=7)
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_trend_by_all_texture_terciles(time, lat, lon, cluster_map, labels, textures, variables, title,
                                       path, cluster_colors=None, show_title=True):
    """
    STL trend curves by tercile of several texture fractions (e.g. silt, clay and sand), inside each soil
    moisture cluster, in one figure.

    cluster_map: 2D (lat, lon) map of the cluster (0 .. k-1), NaN outside the clustered pixels.
    labels: cluster of each clustered pixel (same order as the rows of every "curves" array).
    textures: list of {"name", "terciles": (n_pixels,) tercile inside its cluster (0, 1, 2),
        "tercile_map": 2D map of the terciles, "fraction_values": (n_pixels,) fraction in %}.
    variables: list of {"short_title" (e.g. "soil moisture"), "units", "curves": (n_pixels, n_months),
        "use": (n_pixels,) boolean}.

    Top: one row of maps, the clusters and the terciles of each texture. Below: one column per cluster
    and, for each texture, one row per variable, with the mean curve of each tercile (simple mean of its
    pixels). All the panels of a variable share the vertical scale. Map projection: PlateCarree.
    cluster_colors: one colour per cluster on the map (default: window_colors, the palette in order).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    n_clusters = int(np.nanmax(cluster_map)) + 1
    if cluster_colors is None:
        cluster_colors = window_colors(n_clusters)
    n_rows = len(textures) * len(variables)
    n_maps = 1 + len(textures)
    projection = ccrs.PlateCarree()

    fig = plt.figure(figsize=(13.5, 2.4 + 2.6 * n_rows))
    top = 0.98
    if show_title:
        top = 0.93
    outer = fig.add_gridspec(2, 1, height_ratios=[0.8, 0.95 * n_rows], hspace=0.04, top=top, bottom=0.03)
    map_grid = outer[0].subgridspec(1, n_maps, wspace=0.08)
    curve_grid = outer[1].subgridspec(n_rows, n_clusters, hspace=0.6, wspace=0.22)

    # ---- maps: the clusters, then the terciles of each texture ----
    ax = fig.add_subplot(map_grid[0, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, cluster_map, cmap=ListedColormap(cluster_colors),
                  norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                  transform=projection)
    draw_map_background(ax, "Soil moisture clusters")
    for c in range(n_clusters):
        ax.plot([], [], marker="s", ls="", color=cluster_colors[c], label=f"cluster {c + 1}")
    ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    for i in range(len(textures)):
        texture = textures[i]
        ax = fig.add_subplot(map_grid[0, i + 1], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, texture["tercile_map"], cmap=ListedColormap(TERCILE_COLORS),
                      norm=BoundaryNorm(np.arange(-0.5, 3.5), 3), shading="nearest", transform=projection)
        draw_map_background(ax, f"{texture['name'].capitalize()} terciles")
        # The tercile legend is drawn once, on the last map
        if i == len(textures) - 1:
            for t in range(3):
                ax.plot([], [], marker="s", ls="", color=TERCILE_COLORS[t], label=TERCILE_NAMES[t])
            ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor=INK_MUTED)

    # ---- common vertical scale of each variable (over every texture, cluster and tercile) ----
    limits = []
    for variable in variables:
        all_means = []
        for texture in textures:
            for c in range(n_clusters):
                for t in range(3):
                    members = variable["curves"][(labels == c) & (texture["terciles"] == t) & variable["use"]]
                    all_means.append(members.mean(axis=0))
        low = np.min(all_means)
        high = np.max(all_means)
        margin = 0.08 * (high - low)
        limits.append((low - margin, high + margin))

    # ---- curves: for each texture, one row per variable; one column per cluster ----
    row = 0
    for texture in textures:
        for v in range(len(variables)):
            variable = variables[v]
            for c in range(n_clusters):
                ax = fig.add_subplot(curve_grid[row, c])
                in_cluster = labels == c
                for t in range(3):
                    in_tercile = in_cluster & (texture["terciles"] == t)
                    members = variable["curves"][in_tercile & variable["use"]]
                    range_low = np.min(texture["fraction_values"][in_tercile])
                    range_high = np.max(texture["fraction_values"][in_tercile])
                    ax.plot(time, members.mean(axis=0), color=TERCILE_COLORS[t], lw=1.6,
                            label=f"{range_low:.0f}-{range_high:.0f} %")
                ax.axhline(0.0, color=GRAY, lw=0.7)
                ax.set_ylim(limits[v][0], limits[v][1])
                ylabel = None
                if c == 0:
                    ylabel = variable["units"]
                panel_title = f"Cluster {c + 1}: {texture['name']}, {variable['short_title']}"
                style_axes(ax, ylabel=ylabel, title=panel_title)
                ax.legend(fontsize=6.5, frameon=False, loc="best", labelcolor=INK_MUTED)
            row = row + 1
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_penalty_maps(lat, lon, rows, column_labels, flagged, title, path):
    """
    Maps of the drought penalty of one product (hypothesis H4). One row per measure (e.g. c and c / b),
    one column per version (e.g. linear trend not removed / removed).
    rows: list of {"label", "units", "limit", "maps": list of 2D maps, one per column}.
        Each row has its own symmetric colour scale [-limit, limit]; red = positive (the pixel carries
        the previous dry or wet year).
    flagged: 2D boolean (lat, lon) drawn as small black dots (e.g. CCI pixels without observations),
        or None. Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    n_rows = len(rows)
    n_cols = len(column_labels)
    fig = plt.figure(figsize=(5.2 * n_cols, 3.0 * n_rows + 0.9))
    grid = fig.add_gridspec(n_rows, n_cols, hspace=0.15, wspace=0.12, top=0.86, bottom=0.03)
    for row_number in range(n_rows):
        row = rows[row_number]
        for col in range(n_cols):
            ax = fig.add_subplot(grid[row_number, col], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            mesh = ax.pcolormesh(lon, lat, row["maps"][col], cmap="RdBu_r", vmin=-row["limit"],
                                 vmax=row["limit"], shading="nearest", transform=projection)
            if flagged is not None:
                ax.scatter(lon_2d[flagged], lat_2d[flagged], s=1.5, color=INK, transform=projection)
            draw_map_background(ax, f"{row['label']}, {column_labels[col]}")
            colorbar = fig.colorbar(mesh, ax=ax, shrink=0.75, pad=0.02, extend="both")
            colorbar.set_label(row["units"], color=INK_MUTED, fontsize=8)
    fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_penalty_vs_texture(region_names, fractions, panels, y_label, title, path):
    """
    Scatter of a per-pixel value (e.g. c / b) against the soil texture fractions, one row per region
    and one column per fraction.
    panels: {(region, fraction): {"series": list of series, "note": text written in the panel}}, each
        series {"x", "y", "label", "color", "hollow"}; hollow series are drawn as empty circles (e.g.
        the CCI pixels without observations).
    """
    n_rows = len(region_names)
    n_cols = len(fractions)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.3 * n_rows + 0.6), squeeze=False)
    for row in range(n_rows):
        for col in range(n_cols):
            ax = axes[row, col]
            panel = panels[(region_names[row], fractions[col])]
            for series in panel["series"]:
                if series["hollow"]:
                    ax.scatter(series["x"], series["y"], s=10, facecolors="none", edgecolors=series["color"],
                               linewidths=0.6, label=series["label"])
                else:
                    ax.scatter(series["x"], series["y"], s=6, color=series["color"], alpha=0.6,
                               label=series["label"])
            ax.axhline(0.0, color=GRAY, lw=0.7)
            ax.text(0.98, 0.97, panel["note"], transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                    color=INK, bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": GRAY, "lw": 0.5})
            ylabel = None
            if col == 0:
                ylabel = f"{region_names[row]}\n{y_label}"
            style_axes(ax, ylabel=ylabel, title=f"{fractions[col]} (%)")
            if row == 0 and col == 0:
                ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED, loc="lower left")
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)
