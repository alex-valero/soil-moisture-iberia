"""
Figures of the clustering of pixels (matplotlib; cartopy is imported only inside the map functions).

Same design rules and window colours as stl_tools/plots.py: fixed-order colours, one line per trend
window, legend always present, a single scale per axis.
"""
import os

import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt
import numpy as np

from stl_tools.plots import GRAY, GRID, INK, INK_MUTED, WINDOW_COLORS, window_colors

MAP_EXTENT = [-10.0, 4.6, 35.8, 44.2]   # lon_min, lon_max, lat_min, lat_max (Iberia + Balearic Islands)
NOISE_COLOR = "#d9d9d9"
OTHER_COLOR = "#595959"
N_NAMED = 7   # clusters with their own colour (largest first); the rest are drawn as "other clusters"

# Colours of the Ward groups (k = 3, numbered by size) in the figures of the thesis, so that the same colour
# means the same group in both products (decided on 14-dec-2026). With the 1-year window and with
# ERA5-Land 5 years: 1 north (blue), 2 south-west (orange), 3 east (green). With 5 years, CCI group 3 (north
# and north-east) has no partner in ERA5-Land and gets its own colour, a light yellow (the purple of the
# palette was too close to the blue for colour-blind readers; this yellow stays apart from blue and orange).
UNPAIRED_GROUP_COLOR = "#f2c12e"
THESIS_WARD_COLORS = {}
THESIS_WARD_COLORS[("era5", 5)] = [WINDOW_COLORS[0], WINDOW_COLORS[1], WINDOW_COLORS[2]]
THESIS_WARD_COLORS[("cci", 5)] = [WINDOW_COLORS[0], WINDOW_COLORS[1], UNPAIRED_GROUP_COLOR]
THESIS_WARD_COLORS[("era5", 1)] = [WINDOW_COLORS[0], WINDOW_COLORS[1], WINDOW_COLORS[2]]
THESIS_WARD_COLORS[("cci", 1)] = [WINDOW_COLORS[0], WINDOW_COLORS[1], WINDOW_COLORS[2]]


def save_figure(fig, path):
    """Save the figure as PNG (creating the folder if needed) and close it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def add_map_background(ax, panel_title, title_size):
    """Coastlines, country borders and title of a map panel."""
    import cartopy.feature as cfeature

    ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
    ax.set_title(panel_title, fontsize=title_size, color=INK, loc="left")


def plot_k_distance(curves, k, path, variant="", distance_name="correlation"):
    """
    k-distance graph: one panel per product, one line per window.
    curves: {product label: {window label: sorted k-distances}}.
    distance_name "correlation": y axis = distance 1 - r to the (k-1)-th nearest other pixel
    (r = correlation with that neighbour); "euclidean": Euclidean distance between centred curves
    (m3 m-3), as in Ward.
    """
    products = list(curves)
    fig, axes = plt.subplots(1, len(products), figsize=(6.2 * len(products), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for p in range(len(products)):
        ax = axes[p]
        product = products[p]
        windows = list(curves[product])
        colors = window_colors(len(windows))
        for w in range(len(windows)):
            distances = curves[product][windows[w]]
            ax.plot(np.arange(1, len(distances) + 1), distances, color=colors[w], lw=1.8, label=windows[w])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRAY)
        ax.spines["bottom"].set_color(GRAY)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_title(product, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("pixels sorted by distance", fontsize=9, color=INK_MUTED)
        ax.legend(title="STL trend window", fontsize=8, title_fontsize=8, frameon=False, loc="upper left",
                  labelcolor=INK_MUTED)
    if distance_name == "euclidean":
        axes[0].set_ylabel(f"Euclidean distance to the {k - 1}th nearest pixel (m³ m⁻³)", fontsize=9,
                           color=INK_MUTED)
        title = (f"k-distance graph for DBSCAN, min_samples = {k} (Euclidean distance between the "
                 f"centred STL trend curves: shape and amplitude, as in Ward)")
    else:
        axes[0].set_ylabel(f"distance 1 − r to the {k - 1}th nearest pixel", fontsize=9, color=INK_MUTED)
        title = (f"k-distance graph for DBSCAN, min_samples = {k} (shape of the STL trend; "
                 f"neighbour correlation r = 1 − distance)")
    if variant:
        title = title + "\n" + variant
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_cluster_maps(rows, columns, lat, lon, slope_limit, title, path):
    """
    Grid of maps. Each row is {"label": product label, "kind": "clusters" or "slope",
    "maps": {column label: 2D array}}.
      "clusters": labels from relabel_by_size (0 = largest, -1 = noise, NaN = outside the mask); the first
                  N_NAMED clusters with their own colour, the rest in one "other" colour, noise in light grey.
      "slope":    Theil-Sen slope, colours BrBG in [-slope_limit, slope_limit], m3 m-3 per decade.
    Projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    projection = ccrs.PlateCarree()
    # One colour per label value: -1 (noise), 0 .. N_NAMED-1 (named clusters), N_NAMED (all the others)
    colors = [NOISE_COLOR] + WINDOW_COLORS[:N_NAMED] + [OTHER_COLOR]
    cluster_cmap = ListedColormap(colors)
    cluster_norm = BoundaryNorm(np.arange(-1.5, N_NAMED + 1.5), cluster_cmap.N)

    fig_height = 2.45 * len(rows) + 1.4
    fig = plt.figure(figsize=(3.6 * len(columns) + 1.2, fig_height))
    # Margins in inches (not in fractions of the figure), so tall figures do not get large empty bands
    grid = fig.add_gridspec(len(rows), len(columns), wspace=0.06, hspace=0.25,
                            top=1 - 0.9 / fig_height, bottom=0.8 / fig_height)
    slope_image = None
    for r in range(len(rows)):
        row = rows[r]
        for c in range(len(columns)):
            ax = fig.add_subplot(grid[r, c], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            values = row["maps"][columns[c]]
            if row["kind"] == "clusters":
                shown = np.where(np.isnan(values), np.nan, np.minimum(values, N_NAMED))
                ax.pcolormesh(lon, lat, shown, cmap=cluster_cmap, norm=cluster_norm, shading="nearest",
                              transform=projection)
                if np.nanmax(values) >= 0:
                    n_clusters = int(np.nanmax(values)) + 1
                else:
                    n_clusters = 0
                n_noise = int(np.nansum(values == -1))
                subtitle = f"{n_clusters} clusters, {n_noise} noise"
            else:
                slope_image = ax.pcolormesh(lon, lat, values, cmap="BrBG", vmin=-slope_limit, vmax=slope_limit,
                                            shading="nearest", transform=projection)
                subtitle = "Theil-Sen slope"
            add_map_background(ax, f"{row['label']} · {columns[c]}\n{subtitle}", 8)

    legend_items = [Patch(color=NOISE_COLOR, label="noise")]
    for i in range(N_NAMED):
        legend_items.append(Patch(color=WINDOW_COLORS[i], label=f"cluster {i + 1}"))
    legend_items.append(Patch(color=OTHER_COLOR, label=f"other clusters (> {N_NAMED})"))
    fig.legend(handles=legend_items, loc="lower left", ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.02, 0.0), labelcolor=INK_MUTED, title="clusters (numbered by size)",
               title_fontsize=8)
    if slope_image is not None:
        colorbar_axes = fig.add_axes([0.62, 0.035, 0.3, 0.012])
        colorbar = fig.colorbar(slope_image, cax=colorbar_axes, orientation="horizontal")
        colorbar.set_label("STL trend slope (m³ m⁻³ per decade)", fontsize=8, color=INK_MUTED)
        colorbar.ax.tick_params(labelsize=7)
    fig.suptitle(f"{title}\nProjection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_beta_maps(maps, lat, lon, half_range, path):
    """
    Maps of beta (how strongly each pixel follows the common signal): one row per product, one column
    per window. maps: {product label: {window label: 2D array}}. Colours RdBu_r centred at beta = 1:
    blue = damps the common signal (beta < 1), red = amplifies it (beta > 1); range 1 -/+ half_range.
    Projection: PlateCarree.
    """
    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    products = list(maps)
    windows = list(maps[products[0]])
    fig = plt.figure(figsize=(3.6 * len(windows) + 1.0, 2.5 * len(products) + 1.4))
    grid = fig.add_gridspec(len(products), len(windows), wspace=0.06, hspace=0.25, top=0.86)
    image = None
    for r in range(len(products)):
        for c in range(len(windows)):
            ax = fig.add_subplot(grid[r, c], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            image = ax.pcolormesh(lon, lat, maps[products[r]][windows[c]], cmap="RdBu_r",
                                  vmin=1 - half_range, vmax=1 + half_range, shading="nearest",
                                  transform=projection)
            add_map_background(ax, f"{products[r]} · {windows[c]}", 8)
    colorbar = fig.colorbar(image, ax=fig.axes, orientation="horizontal", fraction=0.04, pad=0.05, shrink=0.5)
    colorbar.set_label("beta (1 = follows the Iberia mean curve; >1 amplifies, <1 damps)", fontsize=8,
                       color=INK_MUTED)
    fig.suptitle("How strongly each pixel's STL trend follows the common (Iberia mean) signal\n"
                 "Projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_dendrograms(trees, last_merges, title, path, cut_clusters=None, show_title=True):
    """
    Truncated dendrograms: only the last `last_merges` merges are drawn, and each leaf shows how many
    pixels it holds. trees: {row label: {column label: scipy linkage matrix}} (e.g. one row per product
    and one column per window). Each panel has its own vertical scale (merge distance in m3/m3).
    cut_clusters: if given, a dashed line marks the height at which the tree splits into that many
    groups (halfway between the merges that leave cut_clusters and cut_clusters - 1 groups).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    from scipy.cluster.hierarchy import dendrogram

    products = list(trees)
    windows = list(trees[products[0]])
    fig, axes = plt.subplots(len(products), len(windows), figsize=(4.2 * len(windows), 3.4 * len(products)),
                             squeeze=False)
    for r in range(len(products)):
        for c in range(len(windows)):
            ax = axes[r, c]
            dendrogram(trees[products[r]][windows[c]], truncate_mode="lastp", p=last_merges, ax=ax,
                       color_threshold=0, above_threshold_color=INK_MUTED, leaf_font_size=6, leaf_rotation=90,
                       show_leaf_counts=True)
            if cut_clusters is not None:
                tree = trees[products[r]][windows[c]]
                # the last row of the tree joins the last 2 groups; the row -(cut_clusters - 1) leaves
                # cut_clusters - 1 groups and the row before it leaves cut_clusters groups
                height = 0.5 * (tree[-cut_clusters, 2] + tree[-(cut_clusters - 1), 2])
                ax.axhline(height, color=WINDOW_COLORS[1], lw=1.2, ls="--", label=f"cut into {cut_clusters} groups")
                ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED, loc="upper right")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(colors=INK_MUTED, labelsize=7)
            ax.tick_params(axis="x", labelsize=6)
            ax.grid(True, axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"{products[r]} · {windows[c]}", fontsize=9, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel("Ward merge distance (m³ m⁻³)", fontsize=8, color=INK_MUTED)
            if r == len(products) - 1:
                ax.set_xlabel("clusters (pixels in each, in brackets)", fontsize=8, color=INK_MUTED)
    if show_title:
        fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_cluster_summary(products, time, lat, lon, slope_limit, curve_label, title, path, show_slope=True, show_title=True):
    """
    Summary of the clusters of ONE window.
    products: {product label: {"clusters": 2D map (0..k-1, NaN outside the mask),
                               "slope": 2D map (m3 m-3 per decade),
                               "curves": (n_pixels, n_months), "labels": (n_pixels,),
                               optional "colors": one colour per cluster (default: WINDOW_COLORS in order),
                               optional "curve_rows": list of (row name, curves (n_pixels, n_months)) to draw
                               several rows of curves for the same clusters, e.g. the trends of two
                               windows; it replaces "curves"}}
    Top row: cluster map and slope map of each product (with show_slope=False, only the cluster maps;
    "slope" and slope_limit are then not used). Then one row per product, with one panel per
    cluster: every curve of the cluster (thin, transparent) and the cluster mean (thick black). The
    panels of a product share the vertical scale; each cluster has the same colour on the map and in
    its curves. Map projection: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap

    product_labels = list(products)

    # Number of clusters (the same in all products)
    n_clusters = 0
    for label in product_labels:
        n_clusters = max(n_clusters, int(np.nanmax(products[label]["clusters"])) + 1)
    # Colours of each product (the same cluster number can have a different colour in each product)
    colors_of_product = {}
    for label in product_labels:
        if "colors" in products[label]:
            colors_of_product[label] = products[label]["colors"]
        else:
            colors_of_product[label] = WINDOW_COLORS[:n_clusters]
    cluster_norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters)
    projection = ccrs.PlateCarree()

    # Layout: a grid of 12 columns; the 4 maps take 3 columns each, the cluster panels 12 / k each
    n_grid_columns = 12
    # Without the slope maps each cluster map is twice as wide, so its row is made taller to fill it
    if show_slope:
        map_row_height = 1.25
    else:
        map_row_height = 1.9
    # Rows of curves of each product: one by default, or the rows given in "curve_rows"
    curve_rows = []     # list of (product label, row name, curves)
    for label in product_labels:
        if "curve_rows" in products[label]:
            for row_name, row_curves in products[label]["curve_rows"]:
                curve_rows.append((label, row_name, row_curves))
        else:
            curve_rows.append((label, "", products[label]["curves"]))
    fig = plt.figure(figsize=(17, 4.0 + 3.0 * len(curve_rows)))
    height_ratios = [map_row_height] + [1] * len(curve_rows)
    grid = fig.add_gridspec(1 + len(curve_rows), n_grid_columns, height_ratios=height_ratios,
                            hspace=0.45, wspace=0.6, top=0.9)

    # Top row: cluster map and slope map of each product (or only the cluster maps)
    if show_slope:
        maps_per_product = 2
    else:
        maps_per_product = 1
    map_width = n_grid_columns // (maps_per_product * len(product_labels))
    slope_image = None
    for i in range(len(product_labels)):
        label = product_labels[i]
        data = products[label]

        first = maps_per_product * i * map_width
        ax = fig.add_subplot(grid[0, first:first + map_width], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, data["clusters"], cmap=ListedColormap(colors_of_product[label]), norm=cluster_norm,
                      shading="nearest", transform=projection)
        add_map_background(ax, f"{label}\nclusters", 9)

        if show_slope:
            first = (2 * i + 1) * map_width
            ax = fig.add_subplot(grid[0, first:first + map_width], projection=projection)
            ax.set_extent(MAP_EXTENT, crs=projection)
            slope_image = ax.pcolormesh(lon, lat, data["slope"], cmap="BrBG", vmin=-slope_limit,
                                        vmax=slope_limit, shading="nearest", transform=projection)
            add_map_background(ax, f"{label}\nTheil-Sen slope", 9)

    if show_slope:
        colorbar = fig.colorbar(slope_image, ax=fig.axes, orientation="vertical", fraction=0.015, pad=0.01,
                                shrink=0.25, anchor=(0.0, 1.0))
        colorbar.set_label("slope (m³ m⁻³ / decade)", fontsize=7, color=INK_MUTED)
        colorbar.ax.tick_params(labelsize=7)

    # One row per product (or per entry of "curve_rows"): the curves of each cluster and their mean
    panel_width = n_grid_columns // n_clusters
    for i in range(len(curve_rows)):
        label, row_name, curves = curve_rows[i]
        pixel_labels = products[label]["labels"]
        if row_name == "":
            row_title = label
        else:
            row_title = f"{label}, {row_name}"
        low, high = np.percentile(curves, [0.5, 99.5])     # same vertical scale for all clusters
        margin = 0.05 * (high - low)
        for c in range(n_clusters):
            ax = fig.add_subplot(grid[1 + i, c * panel_width:(c + 1) * panel_width])
            members = curves[pixel_labels == c]
            for curve in members:
                ax.plot(time, curve, color=colors_of_product[label][c], lw=0.4, alpha=0.08)
            ax.plot(time, members.mean(axis=0), color=INK, lw=2.0, label="cluster mean")
            ax.set_ylim(low - margin, high + margin)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK_MUTED, labelsize=7)
            ax.set_title(f"{row_title} · cluster {c + 1} ({len(members)} pixels)", fontsize=9, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(curve_label, fontsize=8, color=INK_MUTED)
                ax.legend(fontsize=7, frameon=False, loc="upper right", labelcolor=INK_MUTED)
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_group_maps(products, lat, lon, title, path, n_columns=None, show_title=True):
    """
    Maps of the clusters only (no curves), one panel per product, with a legend of the cluster sizes
    under each map.
    products: {panel label: {"clusters": 2D map (0..k-1, NaN outside the mask),
                             "colors": one colour per cluster}}
    n_columns: panels per row (default: all in one row).
    Map projection: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    projection = ccrs.PlateCarree()
    product_labels = list(products)
    if n_columns is None:
        n_columns = len(product_labels)
    n_rows = (len(product_labels) + n_columns - 1) // n_columns
    top = 1.0 - 0.20 / n_rows
    if not show_title:
        top = 0.97
    fig = plt.figure(figsize=(5.2 * n_columns, 3.5 * n_rows + 0.4))
    grid = fig.add_gridspec(n_rows, n_columns, wspace=0.08, hspace=0.35, top=top, bottom=0.17 / n_rows,
                            left=0.02, right=0.98)
    for i in range(len(product_labels)):
        label = product_labels[i]
        clusters = products[label]["clusters"]
        colors = products[label]["colors"]
        n_clusters = len(colors)
        ax = fig.add_subplot(grid[i // n_columns, i % n_columns], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        ax.pcolormesh(lon, lat, clusters, cmap=ListedColormap(colors),
                      norm=BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters), shading="nearest",
                      transform=projection)
        add_map_background(ax, label, 9)

        legend_items = []
        for c in range(n_clusters):
            n_pixels = int(np.nansum(clusters == c))
            legend_items.append(Patch(color=colors[c], label=f"cluster {c + 1} ({n_pixels} pixels)"))
        ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=n_clusters,
                  fontsize=7, frameon=False, labelcolor=INK_MUTED, handlelength=1.2, columnspacing=1.0)
    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=10, color=INK)
    return save_figure(fig, path)


def plot_dbscan_sweep(results, eps_values, min_samples_values, eps_label, large_cluster_pixels, title, path):
    """
    Heat maps of a DBSCAN parameter sweep: one column per product, one row per quantity
    (number of clusters, number of large clusters, % of pixels in the largest cluster, % of noise).
    x axis: eps; y axis: min_samples. The two count rows have the value written in each cell.
    results: {product label: output of clustering.dbscan.dbscan_sweep}.
    """
    quantities = [
        ("n_clusters", "number of clusters (any size)", "viridis", True),
        ("n_large_clusters", f"number of clusters with ≥ {large_cluster_pixels} pixels", "viridis", True),
        ("largest_percentage", "% of the pixels in the largest cluster", "magma", False),
        ("noise_percentage", "% of the pixels that are noise", "magma", False),
    ]
    products = list(results)
    n_eps = len(eps_values)
    fig, axes = plt.subplots(len(quantities), len(products),
                             figsize=(0.32 * n_eps * len(products) + 2.5, 2.9 * len(quantities) + 1.2),
                             squeeze=False)
    # room between rows for the rotated eps labels and the panel titles (before adding colour bars)
    fig.subplots_adjust(hspace=0.75, top=0.92, bottom=0.06)

    # eps tick labels: all of them if few, otherwise every second one
    tick_step = 1
    if n_eps > 16:
        tick_step = 2
    eps_ticks = list(range(0, n_eps, tick_step))
    eps_tick_labels = []
    for j in eps_ticks:
        eps_tick_labels.append(f"{eps_values[j]:g}")

    for q in range(len(quantities)):
        key, label, colormap, write_values = quantities[q]
        # one colour scale per row, common to both products
        if key in ("largest_percentage", "noise_percentage"):
            vmin, vmax = 0, 100
        else:
            row_max = 1
            for product in products:
                row_max = max(row_max, int(results[product][key].max()))
            vmin, vmax = 0, row_max
        for p in range(len(products)):
            ax = axes[q, p]
            values = results[products[p]][key]
            image = ax.imshow(values, cmap=colormap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
            if write_values:
                for i in range(values.shape[0]):
                    for j in range(values.shape[1]):
                        # light text on dark cells, dark text on light cells
                        if values[i, j] > vmin + 0.6 * (vmax - vmin):
                            text_color = INK
                        else:
                            text_color = "white"
                        ax.text(j, i, str(int(values[i, j])), ha="center", va="center", fontsize=6,
                                color=text_color)
            ax.set_xticks(eps_ticks)
            ax.set_xticklabels(eps_tick_labels, rotation=90)
            ax.set_yticks(range(len(min_samples_values)))
            ax.set_yticklabels(min_samples_values)
            ax.tick_params(colors=INK_MUTED, labelsize=7)
            ax.set_title(f"{products[p]} · {label}", loc="left", fontsize=9, color=INK)
            ax.set_xlabel(eps_label, fontsize=8, color=INK_MUTED)
            ax.set_ylabel("min_samples", fontsize=8, color=INK_MUTED)
        colorbar = fig.colorbar(image, ax=axes[q, :].tolist(), fraction=0.02, pad=0.01)
        colorbar.ax.tick_params(labelsize=7, colors=INK_MUTED)

    fig.suptitle(title, fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_dbscan_summary(cluster_maps, sweeps, lat, lon, eps_values, min_samples_values, eps_label,
                        large_cluster_pixels, map_subtitle, title, path, show_title=True):
    """
    Compact DBSCAN figure, one column per product.
    Top row: map of the DBSCAN clusters for one (eps, min_samples), labels from relabel_by_size
    (0 = largest, -1 = noise, NaN = outside the mask), as in plot_cluster_maps.
    Bottom row: heat map of the number of clusters with >= large_cluster_pixels pixels over the whole
    sweep (x: eps, y: min_samples), with the value written in each cell; same colour scale for both
    products.
    cluster_maps: {product label: 2D array}; sweeps: {product label: output of dbscan_sweep}.
    Map projection: PlateCarree.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    projection = ccrs.PlateCarree()
    products = list(cluster_maps)
    colors = [NOISE_COLOR] + WINDOW_COLORS[:N_NAMED] + [OTHER_COLOR]
    cluster_cmap = ListedColormap(colors)
    cluster_norm = BoundaryNorm(np.arange(-1.5, N_NAMED + 1.5), cluster_cmap.N)

    fig = plt.figure(figsize=(5.0 * len(products), 7.6))
    grid = fig.add_gridspec(2, len(products), height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.18,
                            top=0.90, bottom=0.08, left=0.07, right=0.97)

    # Top row: maps
    largest_label = 0
    for p in range(len(products)):
        values = cluster_maps[products[p]]
        ax = fig.add_subplot(grid[0, p], projection=projection)
        ax.set_extent(MAP_EXTENT, crs=projection)
        shown = np.where(np.isnan(values), np.nan, np.minimum(values, N_NAMED))
        ax.pcolormesh(lon, lat, shown, cmap=cluster_cmap, norm=cluster_norm, shading="nearest",
                      transform=projection)
        if np.nanmax(values) >= 0:
            n_clusters = int(np.nanmax(values)) + 1
        else:
            n_clusters = 0
        largest_label = max(largest_label, n_clusters)
        n_noise = int(np.nansum(values == -1))
        if n_clusters == 1:
            cluster_word = "cluster"
        else:
            cluster_word = "clusters"
        add_map_background(ax, f"({chr(97 + p)}) {products[p]}: {map_subtitle}\n"
                               f"{n_clusters} {cluster_word}, {n_noise} noise pixels", 9)

    legend_items = [Patch(color=NOISE_COLOR, label="noise")]
    for i in range(min(largest_label, N_NAMED)):
        legend_items.append(Patch(color=WINDOW_COLORS[i], label=f"cluster {i + 1}"))
    if largest_label > N_NAMED:
        legend_items.append(Patch(color=OTHER_COLOR, label=f"other clusters (> {N_NAMED})"))
    fig.legend(handles=legend_items, loc="center", ncol=len(legend_items), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.475), labelcolor=INK_MUTED)

    # Bottom row: number of large clusters over the sweep
    row_max = 1
    for product in products:
        row_max = max(row_max, int(sweeps[product]["n_large_clusters"].max()))
    n_eps = len(eps_values)
    image = None
    for p in range(len(products)):
        ax = fig.add_subplot(grid[1, p])
        values = sweeps[products[p]]["n_large_clusters"]
        # one colour per count (0, 1, 2, ...)
        count_cmap = plt.get_cmap("viridis", row_max + 1)
        image = ax.imshow(values, cmap=count_cmap, vmin=-0.5, vmax=row_max + 0.5, aspect="auto", origin="lower")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                # dark text on light cells, light text on dark cells
                if values[i, j] > 0.6 * row_max:
                    text_color = INK
                else:
                    text_color = "white"
                ax.text(j, i, str(int(values[i, j])), ha="center", va="center", fontsize=7, color=text_color)
        ax.set_xticks(range(n_eps))
        eps_tick_labels = []
        for j in range(n_eps):
            eps_tick_labels.append(f"{eps_values[j]:g}")
        ax.set_xticklabels(eps_tick_labels, rotation=90)
        ax.set_yticks(range(len(min_samples_values)))
        ax.set_yticklabels(min_samples_values)
        ax.tick_params(colors=INK_MUTED, labelsize=7)
        ax.set_title(f"({chr(97 + len(products) + p)}) {products[p]}: clusters with ≥ {large_cluster_pixels} pixels",
                     loc="left", fontsize=9, color=INK)
        ax.set_xlabel(eps_label, fontsize=8, color=INK_MUTED)
        ax.set_ylabel("MinPts", fontsize=8, color=INK_MUTED)
    colorbar = fig.colorbar(image, ax=fig.axes[-len(products):], fraction=0.02, pad=0.01)
    colorbar.set_ticks(range(row_max + 1))
    colorbar.set_label("number of clusters", fontsize=8, color=INK_MUTED)
    colorbar.ax.tick_params(labelsize=7, colors=INK_MUTED)

    if show_title:
        fig.suptitle(f"{title}\nMap projection: PlateCarree", fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_cluster_mean_curves(rows, columns, time, large_cluster_pixels, curve_label, title, path):
    """
    Grid of panels with the mean curve of each cluster. Each row is {"label": row label,
    "panels": {column label: (curves (n_pixels, n_months), labels from relabel_by_size)}}.
    In each panel: the mean curve of every cluster with >= large_cluster_pixels pixels, in the same
    colour as cluster maps (cluster 1, 2, ... by size), and the mean curve of the noise pixels
    (dashed grey). Smaller clusters are not drawn. All panels share the vertical scale.
    """
    # Same vertical scale for every panel: limits of all the mean curves that are drawn
    lowest = np.inf
    highest = -np.inf
    for row in rows:
        for column in columns:
            curves, labels = row["panels"][column]
            for cluster in range(N_NAMED):
                members = labels == cluster
                if members.sum() >= large_cluster_pixels:
                    mean_curve = curves[members].mean(axis=0)
                    lowest = min(lowest, mean_curve.min())
                    highest = max(highest, mean_curve.max())
    margin = 0.05 * (highest - lowest)

    fig_height = 2.3 * len(rows) + 1.2
    fig = plt.figure(figsize=(5.2 * len(columns) + 0.8, fig_height))
    grid = fig.add_gridspec(len(rows), len(columns), wspace=0.15, hspace=0.6,
                            top=1 - 1.4 / fig_height, bottom=0.4 / fig_height)
    for r in range(len(rows)):
        row = rows[r]
        for c in range(len(columns)):
            curves, labels = row["panels"][columns[c]]
            ax = fig.add_subplot(grid[r, c])
            for cluster in range(N_NAMED):
                members = labels == cluster
                if members.sum() >= large_cluster_pixels:
                    ax.plot(time, curves[members].mean(axis=0), color=WINDOW_COLORS[cluster], lw=1.8,
                            label=f"cluster {cluster + 1} ({members.sum()} px)")
            noise = labels == -1
            if noise.any():
                ax.plot(time, curves[noise].mean(axis=0), color=GRAY, lw=1.2, ls="--",
                        label=f"noise ({noise.sum()} px)")
            ax.set_ylim(lowest - margin, highest + margin)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK_MUTED, labelsize=7)
            ax.set_title(f"{row['label']} · {columns[c]}", fontsize=8, color=INK, loc="left")
            ax.legend(fontsize=6, frameon=False, loc="upper right", labelcolor=INK_MUTED)
            if c == 0:
                ax.set_ylabel(curve_label, fontsize=7, color=INK_MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    return save_figure(fig, path)


def plot_gap_statistic(results, title, path, show_dispersion=True, n_columns=None, show_title=True):
    """
    Gap statistic of each product (one column per product), from clustering/gap.py.
    results: {product label: dict returned by gap_statistic}.
    Top row: log(W_k) of the data and mean log(W*_k) of the reference data (no groups).
    Bottom row: Gap(k) with error bars +- s_k; the k chosen by the rule is marked.
    With show_dispersion=False only the gap row is drawn; then n_columns (if given) puts the gap panels
    in a grid with that many columns (e.g. 4 results in 2 rows of 2).
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    labels = list(results)
    if show_dispersion or n_columns is None:
        n_grid_columns = len(labels)
    else:
        n_grid_columns = n_columns
    if show_dispersion:
        n_rows = 2
        fig_height = 7.0
    else:
        n_rows = (len(labels) + n_grid_columns - 1) // n_grid_columns
        fig_height = 3.6 * n_rows
    fig, axes = plt.subplots(n_rows, n_grid_columns, figsize=(5.2 * n_grid_columns, fig_height), squeeze=False)
    for c in range(len(labels)):
        result = results[labels[c]]
        k = result["k"]
        # panels of this result: the dispersion row and the gap row, or one cell of the grid
        if show_dispersion:
            panel_axes = [axes[0, c], axes[1, c]]
        else:
            panel_axes = [axes[c // n_grid_columns, c % n_grid_columns]]

        if show_dispersion:
            ax = axes[0, c]
            ax.plot(k, result["log_w"], color=WINDOW_COLORS[0], marker="o", lw=1.6, label="data")
            ax.plot(k, result["log_w_reference"], color=WINDOW_COLORS[1], marker="s", lw=1.6,
                    label="reference without groups (mean)")
            ax.set_ylabel("log(W_k)", fontsize=8, color=INK_MUTED)
            ax.set_title(f"{labels[c]}\nwithin-cluster dispersion", fontsize=9, color=INK, loc="left")
            ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED)
            gap_title = "gap statistic"
        else:
            gap_title = f"{labels[c]}: gap statistic"

        ax = panel_axes[-1]
        ax.errorbar(k, result["gap"], yerr=result["s"], color=INK, marker="o", lw=1.4, capsize=3,
                    label="Gap(k) ± s_k")
        if result["best_k"] is not None:
            best = result["best_k"]
            ax.axvline(best, color=WINDOW_COLORS[2], lw=1.2, ls="--", label=f"chosen k = {best}")
        ax.set_ylabel("Gap(k)", fontsize=8, color=INK_MUTED)
        ax.set_title(gap_title, fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED)

        for ax in panel_axes:
            ax.set_xlabel("number of groups k", fontsize=8, color=INK_MUTED)
            ax.set_xticks(k)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK_MUTED, labelsize=7)
    if show_title:
        fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)
