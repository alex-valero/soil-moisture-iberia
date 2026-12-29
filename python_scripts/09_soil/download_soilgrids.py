"""
Download (cut to Iberia) the soil texture of SoilGrids 2.0: clay, sand and silt of the top layer (0-5 cm).

Why: hypothesis H4 (13-nov-2026) asks whether, after very dry periods, soil moisture
recovers worse on some soil types (surface crust, water repellency, cracking clays). The three texture
fractions are downloaded because each mechanism goes with a different one (crust: silt; water
repellency: sand; cracks: clay).

Product: SoilGrids 2.0 (ISRIC; Poggio et al. 2021, SOIL 7, 217-240, doi:10.5194/soil-7-217-2021).
  - 250 m cells, in the native projection of SoilGrids (Interrupted Goode Homolosine).
  - Layer "<variable>_0-5cm_mean": mean prediction for 0-5 cm depth.
  - Int16, no data = -32768. According to the ISRIC documentation clay, sand and silt are in g/kg
    (divide by 10 for %); to be checked: the three fractions of a cell should add up to about 1000.

How (see soil/soilgrids.py for why it is done tile by tile):
  1. Download the VRT of the layer (the list of its tiles).
  2. Find the window of 250 m cells that covers Iberia: the edges of the 0.25 deg analysis grid
     (35.75 to 44.0 N, 9.5 W to 4.5 E) plus a margin, turned into the native projection.
  3. Download every tile that overlaps the window, with retries, and check that it can be read.
  4. Only if all of them are there: read the window from the local VRT and save it as one GeoTIFF,
     as it is (native projection, no resampling). Going to the 0.25 deg grid is a later step.

Resumable: tiles and layers already downloaded are skipped.

Output:
    Data\\soil\\soilgrids\\soilgrids_<variable>_0-5cm_mean_iberia.tif
    Data\\soil\\soilgrids\\tiles\\<variable>\\   (the VRT and the downloaded tiles)

Usage (from CarpetaDeTrabajo, with internet access):
    python python_scripts\\09_soil\\download_soilgrids.py
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from soil.soilgrids import download_file, tile_is_readable, tiles_in_window  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["clay", "sand", "silt"]
DEPTH = "0-5cm"
STATISTIC = "mean"
LAT_MIN, LAT_MAX = 35.75, 44.0      # edges of the 0.25 deg analysis grid
LON_MIN, LON_MAX = -9.5, 4.5
MARGIN_DEGREES = 0.1                # extra margin around the grid edges
BASE_URL = "https://files.isric.org/soilgrids/latest/data"
OUTPUT_DIR = config.RAW_SOILGRIDS_DIR
TILES_DIR = OUTPUT_DIR / "tiles"

# ---------------- steps ----------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
session = requests.Session()   # one connection to the server, reused for every file
failed_layers = []
for variable in VARIABLES:
    layer = f"{variable}_{DEPTH}_{STATISTIC}"
    output_path = OUTPUT_DIR / f"soilgrids_{layer}_iberia.tif"
    if output_path.exists():
        print(f"{layer}: already downloaded")
        continue
    print(f"{layer}", flush=True)

    # 1. The VRT (list of tiles), saved next to where its tiles will go
    layer_dir = TILES_DIR / variable
    vrt_path = layer_dir / f"{layer}.vrt"
    if not vrt_path.exists():
        if not download_file(session, f"{BASE_URL}/{variable}/{layer}.vrt", vrt_path):
            print("   FAILED: could not download the VRT")
            failed_layers.append(layer)
            continue

    # 2. Window that covers Iberia, in cells of the VRT (opening a VRT does not read its tiles).
    #    The edges are sampled at many points because the projection bends straight lines.
    with rasterio.open(vrt_path) as source:
        left, bottom, right, top = transform_bounds(
            "EPSG:4326", source.crs,
            LON_MIN - MARGIN_DEGREES, LAT_MIN - MARGIN_DEGREES,
            LON_MAX + MARGIN_DEGREES, LAT_MAX + MARGIN_DEGREES,
            densify_pts=200)
        window = from_bounds(left, bottom, right, top, transform=source.transform)
        window = window.round_offsets(op="floor").round_lengths(op="ceil")

    # 3. Download the tiles that overlap the window
    tiles = tiles_in_window(vrt_path, window)
    print(f"   window: {int(window.width)} x {int(window.height)} cells, {len(tiles)} tiles", flush=True)
    missing_tiles = []
    for number, relative_path in enumerate(tiles, start=1):
        relative_path = relative_path.replace("./", "", 1)
        tile_path = layer_dir / relative_path
        if tile_path.exists() and tile_is_readable(tile_path):
            continue
        print(f"   tile {number} of {len(tiles)}: {relative_path}", flush=True)
        downloaded = download_file(session, f"{BASE_URL}/{variable}/{relative_path}", tile_path)
        if not downloaded or not tile_is_readable(tile_path):
            missing_tiles.append(relative_path)
    if missing_tiles:
        print(f"   FAILED: {len(missing_tiles)} tiles missing; run again to retry")
        failed_layers.append(layer)
        continue

    # 4. Read the window from the local VRT (all its tiles in the window are now on disk) and save it
    with rasterio.open(vrt_path) as source:
        values = source.read(1, window=window)
        profile = source.profile.copy()
        profile.update(driver="GTiff", width=values.shape[1], height=values.shape[0],
                       transform=source.window_transform(window), compress="deflate",
                       tiled=True, blockxsize=512, blockysize=512)
        nodata = source.nodata
    temp_path = output_path.with_name(output_path.name + ".part")
    with rasterio.open(temp_path, "w", **profile) as destination:
        destination.write(values, 1)
        destination.update_tags(
            source=f"SoilGrids 2.0 (ISRIC), layer {layer}, {BASE_URL}",
            reference="Poggio et al. 2021, SOIL 7, 217-240, doi:10.5194/soil-7-217-2021",
            units="g/kg according to the ISRIC documentation (divide by 10 for %)",
            box="0.25 deg grid edges 35.75-44.0 N, 9.5 W-4.5 E, plus 0.1 deg margin",
            script="download_soilgrids.py")
    temp_path.replace(output_path)
    valid = values != nodata
    print(f"   saved: {output_path}")
    print(f"   cells without data: {100 * (1 - valid.mean()):.1f} %; values: min {values[valid].min()}, "
          f"median {np.median(values[valid]):.0f}, max {values[valid].max()} (raw units)")

# ---------------- checks ----------------
# The three fractions must have no data in the same cells (sea), and add up to about 1000 g/kg
print()
paths = []
for variable in VARIABLES:
    paths.append(OUTPUT_DIR / f"soilgrids_{variable}_{DEPTH}_{STATISTIC}_iberia.tif")
all_there = True
for path in paths:
    if not path.exists():
        print(f"{path.name}: MISSING")
        all_there = False
if failed_layers:
    print("failed (run again to retry):", failed_layers)
if all_there:
    fractions = []
    no_data_masks = []
    for path in paths:
        with rasterio.open(path) as layer_file:
            values = layer_file.read(1)
            no_data_masks.append(values == layer_file.nodata)
            fractions.append(values.astype("float64"))
    same_mask = True
    for mask in no_data_masks[1:]:
        if not np.array_equal(mask, no_data_masks[0]):
            same_mask = False
    print(f"same cells without data in clay, sand and silt: {same_mask}")
    land = ~no_data_masks[0]
    total = fractions[0][land] + fractions[1][land] + fractions[2][land]
    print(f"clay + sand + silt (raw units) on land: min {total.min():.0f}, median {np.median(total):.0f}, "
          f"max {total.max():.0f} (expected about 1000 if the units are g/kg)")
