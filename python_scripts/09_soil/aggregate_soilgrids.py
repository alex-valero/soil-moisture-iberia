"""
SoilGrids 2.0 texture (clay, sand, silt, 0-5 cm) on the 0.25 deg analysis grid.

Choices (decided on 13-nov-2026):
  - Mean fraction per pixel (not the dominant texture class), in %, plus its standard deviation
    inside the pixel (how mixed the soils of the pixel are).
  - A 250 m SoilGrids cell belongs to the 0.25 deg pixel where its centre falls (the same rule as for
    land cover). Simple mean of the cells: the Homolosine projection keeps areas, so all the cells
    have the same area and the simple mean is area-weighted.
  - Cells without data (sea, mainly) are left out of the mean. `land_fraction` keeps how much of the
    pixel had data.

Input:
    Data\\soil\\soilgrids\\soilgrids_<variable>_0-5cm_mean_iberia.tif   (download_soilgrids.py)
Output:
    Data\\SM\\processed\\soil\\soilgrids_texture_0-5cm_025deg.nc
        <variable>_mean, <variable>_std   (%, for clay, sand and silt)
        n_cells, land_fraction            (250 m cells with data, and their share of all the cells)
        iberia_mask                       (copied from the mask, to select the 1000 pixels)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\aggregate_soilgrids.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from soil.aggregate import mean_by_grid_cell  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["clay", "sand", "silt"]
LAYER_SUFFIX = "0-5cm_mean"
RAW_TO_PERCENT = 0.1                # SoilGrids stores g/kg; g/kg / 10 = %
STEP_DEGREES = 0.25
OUTPUT_PATH = config.SOIL_PROCESSED_DIR / "soilgrids_texture_0-5cm_025deg.nc"
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- 1. Analysis grid (from the Iberia mask) ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
lat = mask_file["lat"].values           # descending, cell centres
lon = mask_file["lon"].values
iberia_mask = mask_file["iberia_mask"].values == 1
lat_north = float(lat[0]) + STEP_DEGREES / 2
lon_west = float(lon[0]) - STEP_DEGREES / 2
print(f"grid: {len(lat)} x {len(lon)}, north-west corner {lat_north} N, {lon_west} E; "
      f"{int(iberia_mask.sum())} pixels in the mask")

# ---------------- 2. Mean and standard deviation per pixel ----------------
output = xr.Dataset(coords={"lat": lat, "lon": lon})
for variable in VARIABLES:
    path = config.RAW_SOILGRIDS_DIR / f"soilgrids_{variable}_{LAYER_SUFFIX}_iberia.tif"
    print(f"{variable}: {path.name}", flush=True)
    result = mean_by_grid_cell(path, lat_north, lon_west, STEP_DEGREES, len(lat), len(lon))
    output[f"{variable}_mean"] = (("lat", "lon"), result["mean"] * RAW_TO_PERCENT)
    output[f"{variable}_std"] = (("lat", "lon"), result["std"] * RAW_TO_PERCENT)
    output[f"{variable}_mean"].attrs = {"units": "%", "long_name": f"mean {variable} fraction, 0-5 cm"}
    output[f"{variable}_std"].attrs = {"units": "%",
                                       "long_name": f"standard deviation of the {variable} fraction "
                                                    "of the 250 m cells inside the pixel"}
    if variable == VARIABLES[0]:
        n_cells = result["n_valid"]
        n_all = result["n_all"]

land_fraction = np.full(n_cells.shape, np.nan)
has_cells = n_all > 0
land_fraction[has_cells] = n_cells[has_cells] / n_all[has_cells]
output["n_cells"] = (("lat", "lon"), n_cells)
output["n_cells"].attrs = {"long_name": "number of 250 m SoilGrids cells with data whose centre is in the pixel"}
output["land_fraction"] = (("lat", "lon"), land_fraction)
output["land_fraction"].attrs = {"long_name": "share of the 250 m cells of the pixel that have data (not sea)"}
output["iberia_mask"] = (("lat", "lon"), iberia_mask.astype("int8"))
output.attrs = {
    "source": "SoilGrids 2.0 (ISRIC), layers <variable>_0-5cm_mean; Poggio et al. 2021, "
              "doi:10.5194/soil-7-217-2021",
    "method": "simple mean of the 250 m cells whose centre falls in the 0.25 deg pixel "
              "(equal-area projection, so area-weighted); cells without data left out",
    "script": "aggregate_soilgrids.py",
}

# ---------------- 3. Checks ----------------
total = output["clay_mean"] + output["sand_mean"] + output["silt_mean"]
in_mask = iberia_mask
print()
print(f"clay + sand + silt (%) where there are data: min {float(total.min()):.2f}, "
      f"max {float(total.max()):.2f} (expected 100)")
mask_without_data = int((output["n_cells"].values[in_mask] == 0).sum())
print(f"mask pixels without SoilGrids data: {mask_without_data} of {int(in_mask.sum())}")
print(f"mask pixels: land_fraction min {np.nanmin(land_fraction[in_mask]):.2f}, "
      f"median {np.nanmedian(land_fraction[in_mask]):.2f}; "
      f"250 m cells per pixel: median {np.median(n_cells[in_mask]):.0f}")
for variable in VARIABLES:
    values = output[f"{variable}_mean"].values[in_mask]
    spread = output[f"{variable}_std"].values[in_mask]
    print(f"{variable} in the mask: mean fraction {np.nanmin(values):.1f}-{np.nanmax(values):.1f} % "
          f"(median {np.nanmedian(values):.1f}); std inside the pixel median {np.nanmedian(spread):.1f} %")

# ---------------- 4. Save ----------------
config.SOIL_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
encoding = {}
for name in output.data_vars:
    encoding[name] = COMPRESSION
output.to_netcdf(OUTPUT_PATH, encoding=encoding)
print("saved:", OUTPUT_PATH)
