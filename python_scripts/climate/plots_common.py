"""
Shared piece of the climate figures: the background of the Iberia map panels. Same style as the STL figures (stl_tools/plots.py).
"""
from stl_tools.plots import INK, INK_MUTED


def draw_map_background(ax, panel_title, title_size=9):
    """Coastlines, country borders and title of a map panel (PlateCarree, Iberia)."""
    import cartopy.feature as cfeature

    ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
    ax.set_title(panel_title, fontsize=title_size, color=INK, loc="left")
