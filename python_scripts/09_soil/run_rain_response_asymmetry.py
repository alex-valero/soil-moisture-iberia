"""
Asymmetric drought penalty per pixel (hypothesis H4, decided on 16-nov-2026): does coming
from a dry period weigh more than coming from a wet one?

From the residual and D already computed by run_rain_response.py:

    residual = c0 + c_dry * min(D, 0) + c_wet * max(D, 0)   [+ d * time]

  - c_dry: how much the residual drops per mm/day of rain deficit in the previous 12 months.
  - c_wet: how much it rises per mm/day of rain surplus.
  - asymmetry = c_dry - c_wet > 0: dry periods weigh more than wet ones (what a crust would do).
  - All three also divided by b (response to the rain of the last 3 months), as for c.

Choices:
  - One fit with a bend at D = 0 (both sides share the intercept), not two separate fits.
  - Slow drift: removed by fitting a straight line in time together (version "with_time"), instead of
    detrending D, so that D < 0 still means "drier than normal". Also without it ("no_time").
  - A pixel needs at least 12 months on each side of D = 0.

Input:
    Data\\SM\\processed\\soil\\rain_response_<product>_2011-2024.nc   (run_rain_response.py)
Output:
    Data\\SM\\processed\\soil\\rain_response_asymmetry_<product>_2011-2024.nc
        c_dry, c_wet, asymmetry, and the same divided by b, for "no_time" and "with_time"
        n_dry_months, n_wet_months

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\run_rain_response_asymmetry.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from soil.rain_response import asymmetric_response  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
VERSIONS = {"no_time": False, "with_time": True}
COMPRESSION = {"zlib": True, "complevel": 4}

for product in PRODUCTS_TO_RUN:
    print(f"\n{product}")
    source = xr.open_dataset(config.SOIL_PROCESSED_DIR / f"rain_response_{product}_2011-2024.nc")
    pixels = np.isfinite(source["b"].values)
    residual = source["residual"].values[:, pixels]
    dryness = source["dryness"].values[:, pixels]
    b = source["b"].values[pixels]

    output = xr.Dataset(coords={"lat": source["lat"].values, "lon": source["lon"].values})
    for version in VERSIONS:
        result = asymmetric_response(residual, dryness, VERSIONS[version])
        values = {
            "c_dry": result["c_dry"],
            "c_wet": result["c_wet"],
            "asymmetry": result["c_dry"] - result["c_wet"],
        }
        for name in ["c_dry", "c_wet", "asymmetry"]:
            for divided in [False, True]:
                pixel_values = values[name]
                variable = f"{name}_{version}"
                units = "m3 m-3 per mm/day"
                if divided:
                    pixel_values = pixel_values / b
                    variable = f"{name}_over_b_{version}"
                    units = "no units"
                values_map = np.full(pixels.shape, np.nan)
                values_map[pixels] = pixel_values
                output[variable] = (("lat", "lon"), values_map)
                output[variable].attrs = {"units": units}
        n_done = int(np.isfinite(result["c_dry"]).sum())
        median_asymmetry = np.nanmedian(values["asymmetry"] / b)
        print(f"   {version}: pixels with both sides {n_done} of {int(pixels.sum())}; "
              f"median asymmetry / b {median_asymmetry:+.3f}")
        if version == "no_time":
            for name in ["n_dry_months", "n_wet_months"]:
                values_map = np.full(pixels.shape, np.nan)
                values_map[pixels] = result[name]
                output[name] = (("lat", "lon"), values_map)
    print(f"   months coming from a dry period: median {np.nanmedian(output['n_dry_months'].values):.0f} of 166")

    output["no_cci_observations"] = source["no_cci_observations"]
    output.attrs = {"product": product, "script": "run_rain_response_asymmetry.py",
                    "model": "residual = c0 + c_dry*min(D,0) + c_wet*max(D,0) [+ d*time]",
                    "asymmetry": "c_dry - c_wet (> 0: dry periods weigh more than wet ones)"}
    path = config.SOIL_PROCESSED_DIR / f"rain_response_asymmetry_{product}_2011-2024.nc"
    encoding = {}
    for name in output.data_vars:
        encoding[name] = COMPRESSION
    output.to_netcdf(path, encoding=encoding)
    print("   saved:", path)
