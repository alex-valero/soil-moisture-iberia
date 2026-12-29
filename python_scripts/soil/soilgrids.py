"""
Download of SoilGrids 2.0 layers from the ISRIC WebDAV server, tile by tile.

Each SoilGrids layer is published as a virtual raster (VRT): a small XML file that lists many GeoTIFF
tiles of 450 x 450 cells (tiles that are only sea do not exist). Reading the VRT directly over the
internet is not safe with the ISRIC server: when a tile fails to download, GDAL prints an error and
fills that tile with "no data" without stopping (seen on 13-nov-2026). So the tiles that cover the
area are downloaded one by one, with retries and a check, and the VRT is then read locally.
"""
import time
import xml.etree.ElementTree as ElementTree

import rasterio


def download_file(session, url, path, attempts=20, wait_seconds=2, connect_seconds=10, read_seconds=60):
    """
    Download `url` into `path`, retrying when the connection fails (the ISRIC server often does not
    answer when a new connection is opened, seen on 13-nov-2026).

    `session` is a requests.Session: it keeps the connection to the server open between files, so
    that most files do not need a new connection. The waiting time is short for connecting (a failed
    connection is retried soon) and longer for reading. The file is written first with a ".part"
    suffix, so that a cut download never leaves a broken file with the final name.
    Returns True if the file was downloaded.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, timeout=(connect_seconds, read_seconds))
            response.raise_for_status()
            with open(temp_path, "wb") as file:
                file.write(response.content)
            temp_path.replace(path)
            return True
        except Exception as error:
            print(f"      attempt {attempt} of {attempts} failed ({error.__class__.__name__})", flush=True)
            time.sleep(wait_seconds)
    return False


def tiles_in_window(vrt_path, window):
    """
    Relative paths (as written in the VRT) of the tiles that overlap `window`, a rasterio Window in
    cells of the VRT. The position of each tile in the VRT is its <DstRect>.
    """
    window_col_start = window.col_off
    window_col_end = window.col_off + window.width
    window_row_start = window.row_off
    window_row_end = window.row_off + window.height

    root = ElementTree.parse(str(vrt_path)).getroot()
    tiles = []
    for source in root.iter():
        if source.tag not in ["ComplexSource", "SimpleSource"]:
            continue
        rectangle = source.find("DstRect")
        col_start = float(rectangle.get("xOff"))
        col_end = col_start + float(rectangle.get("xSize"))
        row_start = float(rectangle.get("yOff"))
        row_end = row_start + float(rectangle.get("ySize"))
        overlaps_cols = col_start < window_col_end and col_end > window_col_start
        overlaps_rows = row_start < window_row_end and row_end > window_row_start
        if overlaps_cols and overlaps_rows:
            tiles.append(source.find("SourceFilename").text)
    return tiles


def tile_is_readable(path):
    """True if the GeoTIFF at `path` opens and its values can be read (catches truncated files)."""
    try:
        with rasterio.open(path) as tile:
            tile.read(1)
        return True
    except Exception:
        return False
