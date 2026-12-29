"""
Maps of the land cover classes at native resolution (matplotlib + cartopy).

Each map is drawn in the projection of its own data (CCI LC: PlateCarree, lat/lon; CORINE: ETRS89-LAEA,
EPSG:3035), so no class is resampled or reprojected. The figure is sized so that one pixel of the image
is one cell of the map (CCI 300 m, CORINE 100 m): zoom in to see the detail. Colours are the official
ones of each product; the legend lists only the classes present in the map. The outline of the
1000-pixel Iberia mask (0.25 deg grid) is drawn on top.
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import config
from land_cover.fractions import dominant_group
from stl_tools.plots import INK, INK_MUTED

DPI = 100
NO_CLASS_COLOUR = "#ffffff"   # no data / outside the coverage
MASK_OUTLINE_COLOUR = "#000000"
MASK_UPSAMPLING = 20          # sub-cells per 0.25 deg cell, so the contour follows the cell edges


def corine_projection():
    """Cartopy version of EPSG:3035 (ETRS89-LAEA Europe)."""
    import cartopy.crs as ccrs

    return ccrs.LambertAzimuthalEqualArea(central_longitude=10, central_latitude=52,
                                          false_easting=4321000, false_northing=3210000,
                                          globe=ccrs.Globe(ellipse="GRS80"))


def colour_image(values, colour_of_value):
    """
    RGB image (uint8) of a class map. values: 2D array of uint8 values (0-255);
    colour_of_value: {value: '#rrggbb'}; values not in it get NO_CLASS_COLOUR.
    A 256-entry lookup table is used so the image is built in one step, without float copies.
    """
    lookup = np.zeros((256, 3), dtype=np.uint8)
    lookup[:] = hex_to_rgb(NO_CLASS_COLOUR)
    for value in colour_of_value:
        lookup[value] = hex_to_rgb(colour_of_value[value])
    return lookup[values]


def hex_to_rgb(colour):
    return [int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)]


def iberia_mask_outline():
    """
    The 1000-pixel mask upsampled MASK_UPSAMPLING times, with the lat/lon of the sub-cells, so that a
    contour at 0.5 follows the edges of the 0.25 deg cells. Returns (lon, lat, mask) for ax.contour.
    """
    with xr.open_dataset(config.IBERIA_MASK) as ds:
        mask = (ds["iberia_mask"] == 1).values.astype(float)
        lat = ds["lat"].values.astype(float)
        lon = ds["lon"].values.astype(float)
    cell = 0.25
    n = MASK_UPSAMPLING
    fine_mask = np.kron(mask, np.ones((n, n)))
    offsets = (np.arange(n) + 0.5) / n * cell - cell / 2
    fine_lat = np.repeat(lat, n) + np.tile(-offsets, len(lat))   # lat is descending
    fine_lon = np.repeat(lon, n) + np.tile(offsets, len(lon))
    return fine_lon, fine_lat, fine_mask


def plot_class_map(rgb, image_extent, projection, legend_rows, title, path):
    """
    Draw one class map at native resolution and save it as PNG.
    rgb: image from colour_image (north first); image_extent: (left, right, bottom, top) in the
    coordinates of `projection` (the cartopy projection of the data);
    legend_rows: list of (label, colour) of the classes present, in the order they should be listed.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    height, width = rgb.shape[0], rgb.shape[1]

    # Text and lines scale with the image, so they stay readable on maps of very different sizes
    font_points = width / 300
    font_pixels = font_points * DPI / 72
    n_columns = 3
    n_legend_lines = int(np.ceil((len(legend_rows) + 1) / n_columns)) + 2
    legend_pixels = int(n_legend_lines * font_pixels * 1.9)
    title_pixels = int(font_pixels * 5)
    total_height = height + legend_pixels + title_pixels

    fig = plt.figure(figsize=(width / DPI, total_height / DPI), dpi=DPI)
    # The map axes are exactly width x height pixels: one image pixel per map cell
    ax = fig.add_axes([0, legend_pixels / total_height, 1, height / total_height], projection=projection)
    ax.set_extent(image_extent, crs=projection)
    ax.imshow(rgb, extent=image_extent, transform=projection, origin="upper", interpolation="nearest")

    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=width / 5000, edgecolor=INK_MUTED)
    outline_lon, outline_lat, outline_mask = iberia_mask_outline()
    ax.contour(outline_lon, outline_lat, outline_mask, levels=[0.5], colors=MASK_OUTLINE_COLOUR,
               linewidths=width / 2500, transform=ccrs.PlateCarree())

    legend_items = []
    for label, colour in legend_rows:
        legend_items.append(Patch(facecolor=colour, edgecolor=INK_MUTED, linewidth=0.3, label=label))
    legend_items.append(Line2D([0], [0], color=MASK_OUTLINE_COLOUR, lw=width / 2500,
                               label="Iberia mask (1000 pixels, 0.25°)"))
    fig.legend(handles=legend_items, loc="lower left", ncol=n_columns, fontsize=font_points,
               frameon=False, bbox_to_anchor=(0.01, 0.0), labelcolor=INK)

    fig.suptitle(title, fontsize=font_points * 1.3, color=INK, x=0.01, ha="left",
                 y=1 - 0.5 * title_pixels / total_height, va="center")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------------
# Figures of the group fractions on the 0.25 deg grid (step B: how mixed the pixels are)
# ---------------------------------------------------------------------------------------------
MAP_EXTENT = [-10.0, 4.6, 35.8, 44.2]   # lon_min, lon_max, lat_min, lat_max (Iberia + Balearic Islands)
FRACTION_COLORMAP = "YlGnBu"
GRAY_CURVE = "#8c8c8c"

# One fixed colour per group, close to the official colours of the classes they contain
# (chosen so that neighbouring groups can be told apart on the 0.25 deg maps)
GROUP_COLOURS = {
    # CCI groups
    "Rainfed cropland": "#f5e663",
    "Irrigated cropland": "#3fb7e0",
    "Cropland-natural mosaics": "#c9b36b",
    "Herbaceous and grassland": "#b8e186",
    "Forest": "#1b7837",
    "Shrubland and tree-shrub mosaic": "#8c9a3c",
    "Sparse vegetation and bare": "#bdbdbd",
    "Urban": "#d7191c",
    "Water and wetlands": "#2c5aa0",
    # CORINE level 2
    "11 Urban fabric": "#d7191c",
    "12 Industrial, commercial and transport units": "#cc4df2",
    "13 Mine, dump and construction sites": "#7a0177",
    "14 Artificial, non-agricultural vegetated areas": "#ffa6ff",
    "21 Arable land": "#f5e663",
    "22 Permanent crops": "#e0901f",
    "23 Pastures": "#b8e186",
    "24 Heterogeneous agricultural areas": "#a6611a",
    "31 Forests": "#1b7837",
    "32 Scrub and/or herbaceous vegetation associations": "#8c9a3c",
    "33 Open spaces with little or no vegetation": "#bdbdbd",
    "41 Inland wetlands": "#9e9ac8",
    "42 Maritime wetlands": "#dadaeb",
    "51 Inland waters": "#2c5aa0",
    "52 Marine waters": "#66c2a4",
}


def save_figure(fig, path):
    """Save the figure as PNG (creating the folder if needed) and close it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def add_map_background(ax, panel_title):
    """Coastlines, country borders and title of a 0.25 deg map panel."""
    import cartopy.feature as cfeature

    ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
    ax.set_title(panel_title, fontsize=9, color=INK, loc="left")


def plot_group_fraction_maps(group_fraction, group_names, lat, lon, title, path):
    """
    One map per group with its fraction in each pixel (%), a single colour scale 0-100 %.
    group_fraction: (n_groups, n_lat, n_lon) in 0-1, NaN outside the mask. Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    n_groups = len(group_names)
    n_columns = 4
    n_rows = int(np.ceil(n_groups / n_columns))
    fig = plt.figure(figsize=(4.0 * n_columns, 2.9 * n_rows + 1.0))
    grid = fig.add_gridspec(n_rows, n_columns, wspace=0.05, hspace=0.4, top=0.9, bottom=0.1)

    image = None
    for g in range(n_groups):
        ax = fig.add_subplot(grid[g // n_columns, g % n_columns], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        image = ax.pcolormesh(lon, lat, 100 * group_fraction[g], cmap=FRACTION_COLORMAP, vmin=0, vmax=100,
                              shading="nearest", transform=projection)
        mean_percentage = 100 * np.nanmean(group_fraction[g])
        # long names (CORINE level 2) are wrapped so they do not run into the next panel
        wrapped_name = textwrap.fill(group_names[g], 40)
        add_map_background(ax, f"{wrapped_name}\nmean over the mask {mean_percentage:.1f} %")

    colorbar_axes = fig.add_axes([0.3, 0.05, 0.4, 0.015])
    colorbar = fig.colorbar(image, cax=colorbar_axes, orientation="horizontal")
    colorbar.set_label("share of the land area with data of the pixel (%)", fontsize=9, color=INK_MUTED)
    fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid, 1000 pixels of the Iberia mask)",
                 fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_dominant_group(group_fraction, group_names, lat, lon, title, path, only_present=False, show_title=True):
    """
    Two maps: the group with the largest fraction in each pixel, and that largest fraction (%).
    only_present=True: the legend lists only the groups that dominate at least one pixel.
    Projection: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    projection = ccrs.PlateCarree()
    dominant_index, dominant_fraction = dominant_group(group_fraction)

    colours = []
    for name in group_names:
        colours.append(GROUP_COLOURS[name])
    group_cmap = ListedColormap(colours)
    group_norm = BoundaryNorm(np.arange(-0.5, len(group_names) + 0.5), group_cmap.N)

    legend_groups = []
    for g in range(len(group_names)):
        if (not only_present) or int(np.sum(dominant_index == g)) > 0:
            legend_groups.append(g)
    n_legend_rows = int(np.ceil(len(legend_groups) / 2))
    fig = plt.figure(figsize=(13, 5.0 + 0.22 * n_legend_rows))
    legend_share = 0.22 * n_legend_rows / (5.0 + 0.22 * n_legend_rows)   # part of the height for the legend
    grid = fig.add_gridspec(1, 2, wspace=0.05, top=0.85, bottom=legend_share + 0.08)

    ax = fig.add_subplot(grid[0, 0], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    ax.pcolormesh(lon, lat, dominant_index, cmap=group_cmap, norm=group_norm, shading="nearest",
                  transform=projection)
    add_map_background(ax, "Dominant group (largest fraction of the pixel)")

    legend_items = []
    for g in legend_groups:
        n_pixels = int(np.sum(dominant_index == g))
        legend_items.append(Patch(facecolor=colours[g], edgecolor=INK_MUTED, linewidth=0.3,
                                  label=f"{group_names[g]} ({n_pixels} pixels)"))
    # legend under both maps, so long names do not overlap the colour bar of the right map
    fig.legend(handles=legend_items, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=2, fontsize=7.5,
               frameon=False, labelcolor=INK, title="Dominant group", title_fontsize=8)

    ax = fig.add_subplot(grid[0, 1], projection=projection)
    ax.set_extent(MAP_EXTENT, crs=projection)
    image = ax.pcolormesh(lon, lat, 100 * dominant_fraction, cmap=FRACTION_COLORMAP, vmin=0, vmax=100,
                          shading="nearest", transform=projection)
    add_map_background(ax, "Fraction of the dominant group")
    colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
    colorbar.set_label("share of the land area with data of the pixel (%)", fontsize=9, color=INK_MUTED)

    if show_title:
        fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid, 1000 pixels of the Iberia mask)",
                     fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_group_trend_curves(results, time, lat, lon, mask, y_label, title, path, n_columns=1, show_title=True,
                            show_footnote=True):
    """
    One panel pair per plotted group: on the left, the map of the selected pixels (group colour) over the
    mask (light grey); on the right, the STL trend curve of every selected pixel (thin, grey), the
    median (dark line) and the 25-75 % band (group colour). Same y scale in every pair.
    The pairs fill n_columns columns, row by row (n_columns=1: one row per group).
    results: output of land_cover.curves.group_trend_curves. Projection of the maps: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    show_footnote=False leaves out the note under the panels (thesis figures, where the caption and the text say it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import ListedColormap

    projection = ccrs.PlateCarree()
    plotted = []
    skipped = []
    for result in results:
        if result["plotted"]:
            plotted.append(result)
        else:
            skipped.append(f"{result['name']} ({result['n_pixels']})")

    # one y scale for all pairs: the 1-99 % range of all the curves shown
    all_values = []
    for result in plotted:
        all_values.append(result["curves"].ravel())
    all_values = np.concatenate(all_values)
    y_min, y_max = np.percentile(all_values, [1, 99])
    margin = 0.08 * (y_max - y_min)

    n_rows = int(np.ceil(len(plotted) / n_columns))
    height = 2.3 * n_rows + 1.8
    curves_ratio = 3.2
    width = 13
    if n_columns > 1:
        curves_ratio = 2.2
        width = 8 * n_columns
    width_ratios = []
    for c in range(n_columns):
        width_ratios = width_ratios + [1, curves_ratio]
    fig = plt.figure(figsize=(width, height))
    # wspace leaves room for the y label of the curves between the map and the curves
    grid = fig.add_gridspec(n_rows, 2 * n_columns, width_ratios=width_ratios, wspace=0.28, hspace=0.45,
                            top=1 - 0.9 / height, bottom=1.0 / height, left=0.03, right=0.98)
    mask_cmap = ListedColormap(["#e0e0e0"])

    for i in range(len(plotted)):
        result = plotted[i]
        colour = GROUP_COLOURS[result["name"]]
        r = i // n_columns
        c = i % n_columns

        ax = fig.add_subplot(grid[r, 2 * c], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, np.where(mask, 1.0, np.nan), cmap=mask_cmap, shading="nearest",
                      transform=projection)
        ax.pcolormesh(lon, lat, np.where(result["selected"], 1.0, np.nan), cmap=ListedColormap([colour]),
                      shading="nearest", transform=projection)
        add_map_background(ax, textwrap.fill(result["name"], 34) + f"\n{result['n_pixels']} pixels")

        ax = fig.add_subplot(grid[r, 2 * c + 1])
        for curve in result["curves"]:
            ax.plot(time, curve, color=GRAY_CURVE, lw=0.4, alpha=0.35)
        ax.fill_between(time, result["p25"], result["p75"], color=colour, alpha=0.55, lw=0,
                        label="25-75 % of the pixels")
        ax.plot(time, result["median"], color=INK, lw=1.8, label="median")
        ax.set_ylim(y_min - margin, y_max + margin)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_ylabel(y_label, fontsize=8, color=INK_MUTED)
        if i == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2, labelcolor=INK_MUTED)

    footnote = "Thin grey lines: STL trend of each selected pixel. Maps: selected pixels (colour) within the mask (grey)."
    if skipped:
        # wrapped, so a long list of groups does not widen the figure
        skipped_text = textwrap.fill("Not shown (fewer pixels than the minimum): " + ", ".join(skipped), 170)
        footnote = footnote + "\n" + skipped_text
    if show_footnote:
        fig.text(0.01, 0.005, footnote, fontsize=8, color=INK_MUTED, va="bottom")
    if show_title:
        fig.suptitle(f"{title}\nMaps: PlateCarree projection (0.25° grid)", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_dominant_fraction_histograms(dominant_fractions, title, path):
    """
    Histogram of the fraction of the dominant group over the mask pixels, one panel per product.
    dominant_fractions: {product label: 1D array of dominant fractions (0-1) of the mask pixels}.
    Bins of 5 %.
    """
    labels = list(dominant_fractions)
    fig, axes = plt.subplots(1, len(labels), figsize=(6.0 * len(labels), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.arange(0, 105, 5)
    for p in range(len(labels)):
        ax = axes[p]
        values = 100 * dominant_fractions[labels[p]]
        ax.hist(values, bins=bins, color="#2c7fb8", edgecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_xlim(0, 100)
        ax.set_title(f"{labels[p]}  (median {np.median(values):.0f} %)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("fraction of the dominant group in the pixel (%)", fontsize=9, color=INK_MUTED)
    axes[0].set_ylabel("number of pixels", fontsize=9, color=INK_MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)


# ---------------------------------------------------------------------------------------------
# Figures of the land cover change between years (net change of land_cover/change.py)
# ---------------------------------------------------------------------------------------------
CHANGE_COLORMAP = "OrRd"


def plot_net_change_maps(net_changes, lat, lon, title, path):
    """
    One map per entry with the net land cover change of each pixel (%), one colour scale for all
    maps: 0 to the 99th percentile of all the values (larger values in the darkest colour).
    net_changes: {panel title: (n_lat, n_lon) net change in 0-1, NaN outside the mask}.
    Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    panel_titles = list(net_changes)

    all_values = []
    for panel_title in panel_titles:
        values = net_changes[panel_title]
        all_values.append(values[~np.isnan(values)])
    colour_max = 100 * float(np.percentile(np.concatenate(all_values), 99))

    fig = plt.figure(figsize=(6.5 * len(panel_titles), 5.6))
    grid = fig.add_gridspec(1, len(panel_titles), wspace=0.05, top=0.82, bottom=0.17)
    image = None
    for p in range(len(panel_titles)):
        values = 100 * net_changes[panel_titles[p]]
        ax = fig.add_subplot(grid[0, p], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        image = ax.pcolormesh(lon, lat, values, cmap=CHANGE_COLORMAP, vmin=0, vmax=colour_max,
                              shading="nearest", transform=projection)
        statistics = (f"median {np.nanmedian(values):.1f} %, 95th percentile "
                      f"{np.nanpercentile(values, 95):.1f} %, max {np.nanmax(values):.1f} %")
        add_map_background(ax, f"{panel_titles[p]}\n{statistics}")

    colorbar_axes = fig.add_axes([0.3, 0.1, 0.4, 0.025])
    colorbar = fig.colorbar(image, cax=colorbar_axes, orientation="horizontal", extend="max")
    colorbar.set_label("net change: share of the pixel that changed group (%)", fontsize=9, color=INK_MUTED)
    fig.suptitle(f"{title}\nProjection: PlateCarree (0.25° grid, 1000 pixels of the Iberia mask)",
                 fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_net_change_series(years, mean_change, reference_year, version_change_after, title, path):
    """
    Mean over the mask pixels of the net change of each year with respect to reference_year (%).
    A dotted vertical line between version_change_after and the next year marks the change of
    version of the product (None: no line).
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(years, 100 * np.asarray(mean_change), color="#2c7fb8", lw=1.8, marker="o", markersize=4)
    if version_change_after is not None:
        ax.axvline(version_change_after + 0.5, color=INK_MUTED, lw=1, ls=":")
        ax.text(version_change_after + 0.6, 0.97, "change of product version", transform=ax.get_xaxis_transform(),
                fontsize=8, color=INK_MUTED, va="top")
    ax.set_xticks(years)
    ax.set_xlim(years[0] - 0.5, years[-1] + 0.5)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.set_ylabel(f"mean net change since {reference_year}\n(% of the pixel)", fontsize=9, color=INK_MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    return save_figure(fig, path)
