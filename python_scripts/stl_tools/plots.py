"""
Figures of the STL analysis (matplotlib; cartopy is imported only inside the map function).

Design rules: thin lines, subtle grid, a single scale per axis (never a twin axis), a legend whenever
there are 2 or more series, text in dark grey (not in the series colour). Trend windows get clearly
distinct colours, always in the same order (first window -> first colour); the two products (ERA5,
CCI) use their own two colours.
"""
import os

import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt
import numpy as np

# Colours of the text and the axes
INK = "#262626"
INK_MUTED = "#595959"
GRID = "#e6e6e6"
GRAY = "#8c8c8c"
PRODUCT_COLORS = {"era5": "#d95f02", "cci": "#1b6ca8"}
MONTHS = list("JFMAMJJASOND")
# Colours of the trend windows, in fixed order: blue, orange, aqua, yellow, magenta, green, violet, red
# (categorical slots of the validated reference palette of the dataviz guide).
WINDOW_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAP_EXTENT = [-10.0, 4.6, 35.8, 44.2]  # lon_min, lon_max, lat_min, lat_max (Iberia + Balearic Islands)


def window_colors(n):
    """The first n window colours, in fixed order (never repeated)."""
    if n > len(WINDOW_COLORS):
        raise ValueError(f"at most {len(WINDOW_COLORS)} trend windows can be plotted together, got {n}")
    return WINDOW_COLORS[:n]


def style_axes(ax, ylabel=None, title=None):
    """Common look of every panel: no top/right border, light grid, grey text."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=8)
    if title:
        ax.set_title(title, loc="left", fontsize=9, color=INK)


def add_legend(ax, outside=True):
    """Legend just above the top-right corner of the panel (outside) or inside, top right."""
    if outside:
        ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  labelcolor=INK_MUTED, borderaxespad=0.2)
    else:
        ax.legend(fontsize=7.5, frameon=False, loc="upper right", labelcolor=INK_MUTED)


def save_figure(fig, path):
    """Save the figure as PNG (creating the folder if needed) and close it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_decomposition(time, y, components, main_window, title, subtitle, path, units="m³ m⁻³", show_title=True):
    """
    Three panels for ONE pixel of ONE product, with one line per trend window:
      1. the series without its seasonal cycle (grey, using the main window) and the trends,
      2. the residuals,
      3. the mean seasonal cycle (12 months).
    components: {window label: {"trend": array, "seasonal": array, "resid": array}}
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    windows = list(components)
    colors = window_colors(len(windows))
    main = components[main_window]

    fig = plt.figure(figsize=(10, 8.6))
    grid = fig.add_gridspec(3, 1, height_ratios=[3, 2, 2], hspace=0.42)
    ax1 = fig.add_subplot(grid[0])
    ax2 = fig.add_subplot(grid[1], sharex=ax1)
    ax3 = fig.add_subplot(grid[2])

    # Panel 1: series without its cycle, and the trend of each window
    ax1.plot(time, y - main["seasonal"], color=GRAY, lw=0.8, label=f"series − cycle ({main_window})")
    for k in range(len(windows)):
        ax1.plot(time, components[windows[k]]["trend"], color=colors[k], lw=1.8, label=f"trend {windows[k]}")
    style_axes(ax1, units, "Deseasonalized series and trend")
    add_legend(ax1)

    # Panel 2: residual of each window
    for k in range(len(windows)):
        ax2.plot(time, components[windows[k]]["resid"], color=colors[k], lw=0.9, label=f"residual {windows[k]}")
    ax2.axhline(0, color=GRAY, lw=0.6)
    style_axes(ax2, units, "Residual (neither cycle nor trend)")
    add_legend(ax2)

    # Panel 3: mean seasonal cycle (mean of each calendar month) of each window
    month_numbers = time.astype("datetime64[M]").astype(int) % 12 + 1
    for k in range(len(windows)):
        seasonal = components[windows[k]]["seasonal"]
        cycle = []
        for m in range(1, 13):
            cycle.append(seasonal[month_numbers == m].mean())
        ax3.plot(np.arange(12), cycle, color=colors[k], lw=1.6, marker="o", ms=3.5, label=f"cycle {windows[k]}")
    ax3.set_xticks(np.arange(12))
    ax3.set_xticklabels(MONTHS)
    ax3.axhline(0, color=GRAY, lw=0.6)
    style_axes(ax3, units, "Mean seasonal cycle (calendar month)")
    add_legend(ax3)

    if show_title:
        fig.suptitle(f"{title}\n{subtitle}", fontsize=10, color=INK, y=0.995)
    return save_figure(fig, path)


def plot_trend_vs_gapmask(trends, observed_fraction, window, path, units="m³ m⁻³"):
    """
    One column per pixel. Top: trend (window `window`) of ERA5 and CCI, each minus its own mean so
    they can be compared without the absolute difference between products. Bottom: monthly fraction
    of real CCI observations (the rest is gap-filled). Two panels, no twin axis.
    trends: {product: {pixel name: DataArray(time)}};  observed_fraction: {pixel name: DataArray(time)}
    """
    pixel_names = list(observed_fraction)
    n_pixels = len(pixel_names)
    fig, axes = plt.subplots(2, n_pixels, figsize=(3.6 * n_pixels + 0.8, 5.6), sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.12, "wspace": 0.08})
    axes = np.atleast_2d(axes).reshape(2, n_pixels)
    product_labels = {"era5": "ERA5-Land", "cci": "CCI"}

    for j in range(n_pixels):
        name = pixel_names[j]
        top = axes[0, j]
        bottom = axes[1, j]

        # Top: trend of each product minus its mean
        for product in trends:
            trend = trends[product][name]
            top.plot(trend["time"].values, (trend - trend.mean()).values, color=PRODUCT_COLORS[product],
                     lw=1.6, label=product_labels[product])
        top.axhline(0, color=GRAY, lw=0.6)
        if j == 0:
            style_axes(top, units + " (− mean)", name)
        else:
            style_axes(top, None, name)
        top.title.set_fontsize(8)

        # Bottom: fraction of days with a real CCI observation, month by month
        fraction = observed_fraction[name]
        bottom.fill_between(fraction["time"].values, 0, fraction.values, color=PRODUCT_COLORS["cci"],
                            alpha=0.25, lw=0)
        bottom.plot(fraction["time"].values, fraction.values, color=PRODUCT_COLORS["cci"], lw=0.8)
        bottom.set_ylim(0, 1.02)
        bottom.text(0.02, 0.06, f"mean {float(fraction.mean()):.2f}", transform=bottom.transAxes, fontsize=8,
                    color=INK_MUTED)
        if j == 0:
            style_axes(bottom, "CCI observed fraction")
            add_legend(top, outside=False)
        else:
            style_axes(bottom, None)

    fig.suptitle(f"STL trend (window {window}) and fraction of observed CCI data", fontsize=10, color=INK, y=0.99)
    return save_figure(fig, path)


def draw_slope_panel(ax, slope, limit, panel_title):
    """One slope map with coastlines and borders, diverging colours in [-limit, limit]."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    ax.set_extent(MAP_EXTENT, crs=projection)
    image = ax.pcolormesh(slope["lon"].values, slope["lat"].values, slope.values, cmap="BrBG",
                          vmin=-limit, vmax=limit, shading="nearest", transform=projection)
    ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
    ax.set_title(panel_title, fontsize=9, color=INK, loc="left")
    return image


def plot_slope_maps(maps, side_map, limit, side_limit, title, side_title, path,
                    units="m³ m⁻³ per decade", side_units="std per decade", value_name="STL trend slope", show_title=True):
    """
    Grid of slope maps: one row per product and one column per window, all with the same colour scale
    [-limit, limit]; plus one extra map on the right, spanning all rows (side_map, e.g. the slope
    contributed by a ROCK-PCA component), with its own scale and units. With side_map None there is
    no extra map (side_limit, side_title and side_units are then not used).
    maps: {product label: {column label: DataArray(lat, lon)}}; the columns can be windows or periods.
    Brown = drying, green = wetting. Projection: PlateCarree (regular lat/lon).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    products = list(maps)
    windows = list(maps[products[0]])
    n_columns = len(windows)
    if side_map is not None:
        n_columns = n_columns + 1
    fig = plt.figure(figsize=(3.6 * n_columns + 1.0, 2.4 * len(products) + 1.2))
    grid = fig.add_gridspec(len(products), n_columns, wspace=0.08, hspace=0.22, top=0.86)

    image = None
    for row in range(len(products)):
        for col in range(len(windows)):
            ax = fig.add_subplot(grid[row, col], projection=projection)
            panel_title = f"{products[row]} · {windows[col]}"
            if products[row] == "":   # single row without a label
                panel_title = windows[col]
            image = draw_slope_panel(ax, maps[products[row]][windows[col]], limit, panel_title)
    colorbar = fig.colorbar(image, ax=fig.axes, orientation="horizontal", fraction=0.04, pad=0.04, shrink=0.6)
    colorbar.set_label(f"{value_name} ({units})", fontsize=9, color=INK_MUTED)

    if side_map is not None:
        ax_side = fig.add_subplot(grid[:, len(windows)], projection=projection)
        side_image = draw_slope_panel(ax_side, side_map, side_limit, side_title)
        side_colorbar = fig.colorbar(side_image, ax=ax_side, orientation="vertical", fraction=0.05, pad=0.03,
                                     shrink=0.7)
        side_colorbar.set_label(side_units, fontsize=9, color=INK_MUTED)

    if show_title:
        fig.suptitle(f"{title}\nBrown = drying, green = wetting. Projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)
