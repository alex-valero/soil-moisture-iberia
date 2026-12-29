"""
Animated maps of the centred STL trend of the long series (1991-2024), month by month: an interactive HTML
page and a GIF (added on 30-nov-2026, maybe for the presentation).

Choices (30-nov-2026):
  - Value: centred STL trend = trend of each month minus the pixel's own 1991-2024 mean (m3/m3), as the
    centred curves of the Ward clusters, but as a map. Brown = below the pixel's mean, green = above.
  - Both products and both windows (1 and 5 years): 4 panels, one row per window.
  - STL of 1991-2024 already computed (05_stl/run_stl_1991_2024.py).
Detail: one symmetric colour scale per window (98th percentile of |centred trend|
over both products), so the two products are comparable within a row; the 1-year trend moves more, so it
gets a wider scale than the 5-year one.

Outputs:
    figures\\stl\\03_long_series\\centred_stl_trend_1991_2024.html   (open with a browser; no internet needed)
    figures\\stl\\03_long_series\\centred_stl_trend_1991_2024.gif

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\make_trend_animation_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools.data import PRODUCTS, load_mask  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import load_stl_cube  # noqa: E402
from stl_tools.trend_animation import centred_trend, map_lines, save_trend_gif, write_trend_html  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 5]           # one row of panels per window
GIF_FRAMES_PER_SECOND = 10
OUT_DIR = config.FIGURES_DIR / "stl" / "03_long_series"
TITLE = "Centred STL trend of soil moisture, 1991-2024 (trend minus its own 1991-2024 mean, per pixel)"

# ---------------- 1. Centred trends ----------------
mask = load_mask()
pixels = mask.values
panels = []
row_limits = []
times = None
lat = None
lon = None
for row in range(len(TREND_WINDOWS_YEARS)):
    years = TREND_WINDOWS_YEARS[row]
    row_values = []
    for product in PRODUCTS_TO_RUN:
        path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{years}y.nc"
        trend = load_stl_cube(str(path))["trend"].transpose("time", "lat", "lon")
        values = trend.values.astype("float64")
        values[:, ~pixels] = np.nan
        centred = centred_trend(values)
        if np.isnan(centred[:, pixels]).any():
            raise ValueError(f"{product} {years}y: NaN inside the mask")
        panels.append({"title": f"{PRODUCTS[product]['label']} · {window_name(years)}", "row": row,
                       "values": centred})
        row_values.append(np.abs(centred[:, pixels]))
        times = pd.DatetimeIndex(trend["time"].values)
        lat = trend["lat"].values
        lon = trend["lon"].values
    limit = float(np.percentile(np.concatenate(row_values, axis=1), 98))
    row_limits.append(round(limit, 4))
    print(f"{window_name(years)}: colour scale +-{limit:.4f} m3/m3")
print(f"months: {len(times)} ({times[0]:%Y-%m} to {times[-1]:%Y-%m}); pixels: {int(pixels.sum())}")

# ---------------- 2. Interactive HTML ----------------
html_path = OUT_DIR / "centred_stl_trend_1991_2024.html"
print("saved:", write_trend_html(panels, row_limits, times, lat, lon, pixels, map_lines(), TITLE, str(html_path)))
print(f"   size: {html_path.stat().st_size / 1e6:.1f} MB")

# ---------------- 3. GIF ----------------
gif_path = OUT_DIR / "centred_stl_trend_1991_2024.gif"
print("saved:", save_trend_gif(panels, row_limits, times, lat, lon, TITLE, str(gif_path),
                               frames_per_second=GIF_FRAMES_PER_SECOND))
print(f"   size: {gif_path.stat().st_size / 1e6:.1f} MB")
