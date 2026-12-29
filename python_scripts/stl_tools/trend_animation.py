"""
Animated maps of the centred STL trend (trend minus its own mean, per pixel), month by month:
  * an interactive HTML page (opens in any browser, no internet needed): time slider, play button, and the
    value of the pixel under the mouse in every panel;
  * a GIF (for slides).
Several panels (e.g. product x window) move together. Colours: BrBG (brown = below the pixel's mean,
green = above), one symmetric scale per panel row.
"""
import base64
import json

import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from stl_tools.plots import INK, INK_MUTED, MAP_EXTENT

SCALE = 100000.0     # values are stored as integers of 1e-5 m3/m3 in the HTML
MISSING = -32768     # integer code for "no value" in the HTML


def centred_trend(trend_values):
    """
    Trend (time, lat, lon) minus the mean of each pixel over the whole series. Pixels that are NaN over
    the whole series (outside the mask) stay NaN.
    """
    has_values = np.isfinite(trend_values).any(axis=0)
    means = np.full(trend_values.shape[1:], np.nan)
    means[has_values] = np.nanmean(trend_values[:, has_values], axis=0)
    return trend_values - means


def map_lines(resolution="10m", tolerance=0.02):
    """
    Coastlines and country borders inside MAP_EXTENT as lists of [lon, lat] points (Natural Earth, read
    with cartopy, simplified with the given tolerance in degrees).
    """
    import cartopy.io.shapereader as shapereader
    from shapely.geometry import box

    window = box(MAP_EXTENT[0], MAP_EXTENT[2], MAP_EXTENT[1], MAP_EXTENT[3])
    sources = [("physical", "coastline"), ("cultural", "admin_0_boundary_lines_land")]
    lines = []
    for category, name in sources:
        path = shapereader.natural_earth(resolution=resolution, category=category, name=name)
        for geometry in shapereader.Reader(path).geometries():
            clipped = geometry.intersection(window)
            if clipped.is_empty:
                continue
            parts = [clipped]
            if hasattr(clipped, "geoms"):
                parts = list(clipped.geoms)
            for part in parts:
                simple = part.simplify(tolerance)
                points = []
                for lon, lat in simple.coords:
                    points.append([round(lon, 3), round(lat, 3)])
                if len(points) > 1:
                    lines.append(points)
    return lines


def brbg_colours(n_colours=101):
    """The BrBG colour map as a list of n_colours hex strings (brown to green)."""
    colour_map = plt.get_cmap("BrBG")
    colours = []
    for i in range(n_colours):
        colours.append(matplotlib.colors.to_hex(colour_map(i / (n_colours - 1))))
    return colours


def write_trend_html(panels, row_limits, times, lat, lon, pixels, lines, title, path):
    """
    Interactive HTML page with one map per panel, all moving with the same time slider.
    panels: list of {"title", "row", "values"}; values: (time, lat, lon) centred trend in m3/m3.
        Panels with the same "row" share the colour scale row_limits[row] (symmetric, m3/m3).
    times: monthly DatetimeIndex; lat, lon: 1D grid coordinates; pixels: 2D boolean mask of the pixels
    shown; lines: output of map_lines.
    """
    rows_index, cols_index = np.nonzero(pixels)
    panel_data = []
    for panel in panels:
        values = panel["values"][:, rows_index, cols_index]          # (time, pixel)
        coded = np.round(values * SCALE)
        coded[~np.isfinite(values)] = MISSING
        coded = coded.astype("<i2")
        panel_data.append({"title": panel["title"], "row": panel["row"],
                           "data": base64.b64encode(coded.tobytes()).decode("ascii")})
    month_labels = []
    for time in times:
        month_labels.append(time.strftime("%Y-%m"))
    payload = {
        "title": title,
        "months": month_labels,
        "lat": np.asarray(lat).round(4).tolist(),
        "lon": np.asarray(lon).round(4).tolist(),
        "pixelRow": rows_index.tolist(),
        "pixelCol": cols_index.tolist(),
        "panels": panel_data,
        "rowLimits": row_limits,
        "extent": MAP_EXTENT,
        "lines": lines,
        "colours": brbg_colours(),
        "scale": SCALE,
        "missing": MISSING,
    }
    page = HTML_TEMPLATE.replace("__TITLE__", title).replace("__PAYLOAD__", json.dumps(payload))
    with open(path, "w", encoding="utf-8") as out:
        out.write(page)
    return path


def save_trend_gif(panels, row_limits, times, lat, lon, title, path, frames_per_second=10, dpi=80):
    """
    GIF with one frame per month: one map per panel (same panels as write_trend_html, laid out in rows by
    "row"), one colour bar per row. Map projection: PlateCarree.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.animation import FuncAnimation, PillowWriter

    projection = ccrs.PlateCarree()
    n_rows = len(row_limits)
    n_cols = int(np.ceil(len(panels) / n_rows))
    fig = plt.figure(figsize=(4.6 * n_cols + 1.2, 3.0 * n_rows + 1.0))
    grid = fig.add_gridspec(n_rows, n_cols, wspace=0.05, hspace=0.25, top=0.84, right=0.86)
    meshes = []
    used_columns = [0] * n_rows
    for panel in panels:
        row = panel["row"]
        ax = fig.add_subplot(grid[row, used_columns[row]], projection=projection)
        used_columns[row] = used_columns[row] + 1
        ax.set_extent(MAP_EXTENT, crs=projection)
        mesh = ax.pcolormesh(lon, lat, panel["values"][0], cmap="BrBG", vmin=-row_limits[row],
                             vmax=row_limits[row], shading="nearest", transform=projection)
        ax.coastlines(resolution="10m", linewidth=0.5, color=INK_MUTED)
        ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor=INK_MUTED)
        ax.set_title(panel["title"], fontsize=9, color=INK, loc="left")
        meshes.append(mesh)
        if used_columns[row] == n_cols:
            bar_ax = fig.add_axes([0.88, ax.get_position().y0, 0.015, ax.get_position().height])
            colorbar = fig.colorbar(mesh, cax=bar_ax, extend="both")
            colorbar.set_label("m³ m⁻³", fontsize=8, color=INK_MUTED)
    date_text = fig.text(0.5, 0.9, "", ha="center", fontsize=14, color=INK, fontweight="bold")
    fig.suptitle(title, fontsize=10, color=INK)

    def draw_frame(month):
        for p in range(len(panels)):
            meshes[p].set_array(panels[p]["values"][month].ravel())
        date_text.set_text(times[month].strftime("%Y-%m"))
        return meshes

    animation = FuncAnimation(fig, draw_frame, frames=len(times), blit=False)
    animation.save(path, writer=PillowWriter(fps=frames_per_second), dpi=dpi)
    plt.close(fig)
    return path


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  body { font-family: Segoe UI, Arial, sans-serif; color: #262626; background: #ffffff; margin: 16px; }
  h1 { font-size: 17px; font-weight: 600; margin: 0 0 4px 0; }
  .note { font-size: 13px; color: #595959; margin-bottom: 10px; }
  .controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  #month { font-size: 22px; font-weight: 700; min-width: 90px; }
  #slider { flex: 1; min-width: 200px; }
  button, select { font-size: 14px; padding: 4px 10px; }
  .grid { display: grid; gap: 10px; }
  .panel { border: 1px solid #ddd; padding: 6px; }
  .panel h2 { font-size: 13px; font-weight: 600; margin: 0 0 4px 0; }
  canvas { width: 100%; height: auto; display: block; }
  .bar { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #595959; margin-top: 4px; }
  .bar canvas { width: 180px; height: 10px; }
  #info { font-size: 14px; min-height: 20px; margin-top: 8px; }
</style>
</head>
<body>
<h1 id="title"></h1>
<div class="note">Centred STL trend: value of the trend in each month minus its own 1991-2024 mean, per pixel
(m³ m⁻³). Brown = below the pixel's mean, green = above. Move the mouse over a map to read the values.</div>
<div class="controls">
  <span id="month"></span>
  <button id="play">Play</button>
  <select id="speed">
    <option value="200">slow</option>
    <option value="80" selected>normal</option>
    <option value="30">fast</option>
  </select>
  <input type="range" id="slider" min="0" value="0">
</div>
<div class="grid" id="grid"></div>
<div id="info"></div>
<script>
const P = __PAYLOAD__;
document.getElementById("title").textContent = P.title;
const nMonths = P.months.length;
const nPixels = P.pixelRow.length;
const nLat = P.lat.length, nLon = P.lon.length;
const dLat = Math.abs(P.lat[1] - P.lat[0]), dLon = Math.abs(P.lon[1] - P.lon[0]);
const lonMin = P.extent[0], lonMax = P.extent[1], latMin = P.extent[2], latMax = P.extent[3];
const width = 520, height = Math.round(width * (latMax - latMin) / (lonMax - lonMin));
const nColumns = Math.ceil(P.panels.length / P.rowLimits.length);
const gridDiv = document.getElementById("grid");
gridDiv.style.gridTemplateColumns = "repeat(" + nColumns + ", minmax(0, 1fr))";

function decode(text) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Int16Array(bytes.buffer);
}
function x(lon) { return (lon - lonMin) / (lonMax - lonMin) * width; }
function y(lat) { return (latMax - lat) / (latMax - latMin) * height; }
function colour(value, limit) {
  let f = (value / limit + 1) / 2;
  if (f < 0) f = 0;
  if (f > 1) f = 1;
  return P.colours[Math.round(f * (P.colours.length - 1))];
}

// pixel index in the grid -> index in the data
const pixelIndex = new Map();
for (let k = 0; k < nPixels; k++) pixelIndex.set(P.pixelRow[k] * nLon + P.pixelCol[k], k);

const panels = [];
for (const panel of P.panels) {
  const div = document.createElement("div");
  div.className = "panel";
  const h2 = document.createElement("h2");
  h2.textContent = panel.title;
  const canvas = document.createElement("canvas");
  canvas.width = width; canvas.height = height;
  const limit = P.rowLimits[panel.row];
  const bar = document.createElement("div");
  bar.className = "bar";
  const barCanvas = document.createElement("canvas");
  barCanvas.width = 180; barCanvas.height = 10;
  const barContext = barCanvas.getContext("2d");
  for (let i = 0; i < 180; i++) {
    barContext.fillStyle = colour((i / 179 * 2 - 1) * limit, limit);
    barContext.fillRect(i, 0, 1, 10);
  }
  bar.append((-limit).toFixed(3), barCanvas, "+" + limit.toFixed(3) + " m³ m⁻³");
  div.append(h2, canvas, bar);
  gridDiv.append(div);
  panels.push({canvas: canvas, context: canvas.getContext("2d"), data: decode(panel.data), limit: limit,
               title: panel.title});
  canvas.addEventListener("mousemove", event => showValues(event, canvas));
  canvas.addEventListener("mouseleave", () => { document.getElementById("info").textContent = ""; });
}

let current = 0;
function draw(month) {
  current = month;
  document.getElementById("month").textContent = P.months[month];
  document.getElementById("slider").value = month;
  for (const panel of panels) {
    const c = panel.context;
    c.fillStyle = "#ffffff";
    c.fillRect(0, 0, width, height);
    for (let k = 0; k < nPixels; k++) {
      const value = panel.data[month * nPixels + k];
      if (value === P.missing) continue;
      const lat = P.lat[P.pixelRow[k]], lon = P.lon[P.pixelCol[k]];
      c.fillStyle = colour(value / P.scale, panel.limit);
      c.fillRect(x(lon - dLon / 2), y(lat + dLat / 2), x(lon + dLon / 2) - x(lon - dLon / 2) + 0.5,
                 y(lat - dLat / 2) - y(lat + dLat / 2) + 0.5);
    }
    c.strokeStyle = "#595959";
    c.lineWidth = 0.8;
    for (const line of P.lines) {
      c.beginPath();
      c.moveTo(x(line[0][0]), y(line[0][1]));
      for (let i = 1; i < line.length; i++) c.lineTo(x(line[i][0]), y(line[i][1]));
      c.stroke();
    }
  }
}

function showValues(event, canvas) {
  const box = canvas.getBoundingClientRect();
  const lon = lonMin + (event.clientX - box.left) / box.width * (lonMax - lonMin);
  const lat = latMax - (event.clientY - box.top) / box.height * (latMax - latMin);
  let row = -1, col = -1;
  for (let i = 0; i < nLat; i++) if (Math.abs(P.lat[i] - lat) <= dLat / 2) row = i;
  for (let j = 0; j < nLon; j++) if (Math.abs(P.lon[j] - lon) <= dLon / 2) col = j;
  const info = document.getElementById("info");
  if (row < 0 || col < 0 || !pixelIndex.has(row * nLon + col)) { info.textContent = ""; return; }
  const k = pixelIndex.get(row * nLon + col);
  let text = P.months[current] + " · pixel " + P.lat[row].toFixed(3) + "°N, " + P.lon[col].toFixed(3) + "°E · ";
  const parts = [];
  for (const panel of panels) {
    const value = panel.data[current * nPixels + k];
    parts.push(panel.title + ": " + (value === P.missing ? "no value" : (value / P.scale).toFixed(4)));
  }
  info.textContent = text + parts.join("  |  ") + " m³ m⁻³";
}

const slider = document.getElementById("slider");
slider.max = nMonths - 1;
slider.addEventListener("input", () => draw(Number(slider.value)));
let timer = null;
document.getElementById("play").addEventListener("click", () => {
  const button = document.getElementById("play");
  if (timer) { clearInterval(timer); timer = null; button.textContent = "Play"; return; }
  button.textContent = "Pause";
  timer = setInterval(() => draw((current + 1) % nMonths), Number(document.getElementById("speed").value));
});
document.getElementById("speed").addEventListener("change", () => {
  if (timer) { document.getElementById("play").click(); document.getElementById("play").click(); }
});
draw(0);
</script>
</body>
</html>
"""
