"""
Response of soil moisture to rain after a dry period, per pixel (hypothesis H4, steps 1-5 of the
method).

For each pixel and product, with monthly anomalies (calendar-month means of 2010-2024 removed):
  1. rain_3 = mean rain anomaly of the month and the 2 months before (3 months).
  2. soil moisture anomaly = a + b * rain_3, fitted with all the analysis months.
  3. residual = what rain_3 does not explain.
  4. D = mean rain anomaly of the 12 months before those 3 months (only looks back).
  5. residual = c0 + c * D, and the same after removing the linear trend in time from both.
     c > 0: the drier the pixel came, the worse the soil responds to new rain.

Choices (decided on 16-nov-2026):
  - Analysis months: March 2011 to December 2024 (166). The first 14 months only feed rain_3 and D
    (no 2009 data used).
  - Rain: E-OBS for CCI, ERA5-Land's own precipitation for ERA5-Land (the model is driven by it).
    Both in mm/day (ERA5-Land is stored as mm per month: divided by the days of the month, as was
    decided for E-OBS).
  - c with and without removing the linear trend; with and without the 81 CCI pixels without any real
    observation (they are flagged here, the choice is made in the figures).
Implementation detail: rain_3 and D are means of monthly anomalies, which is the same as the anomaly
of the accumulated rain except for tiny differences at the ends of the period.

Output (one file per product):
    Data\\SM\\processed\\soil\\rain_response_<product>_2011-2024.nc
        a, b, c0, c, c0_detrended, c_detrended   (lat, lon)
        residual, rain_3, dryness                (time, lat, lon)
        no_cci_observations                      (lat, lon)  1 = CCI series 100 % gap-filled

Usage (from CarpetaDeTrabajo):
    python python_scripts\\09_soil\\run_rain_response.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from soil.rain_response import mean_of_previous_months, monthly_anomalies, rain_response  # noqa: E402
from stl_tools.data import load_cube, load_gapmask, load_mask  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
RAIN_FILES = {
    "cci": (config.CLIMATE_PROCESSED / "eobs_rr_monthly_2010_2024.nc", "rr", "E-OBS"),
    "era5": (config.CLIMATE_PROCESSED / "era5land_tp_monthly_2010_2024.nc", "tp", "ERA5-Land"),
}
RAIN_MONTHS = 3                 # month and the 2 before
DRYNESS_MONTHS = 12             # the 12 months before those
FIRST_ANALYSIS_MONTH = "2011-03-01"
OUT_DIR = config.SOIL_PROCESSED_DIR
COMPRESSION = {"zlib": True, "complevel": 4}

# ---------------- 1. Mask and the CCI pixels without any observation ----------------
mask = load_mask()
pixels = mask.values
gapmask = load_gapmask(mask)
observed_fraction = gapmask.values[:, pixels].mean(axis=0)
no_observations = observed_fraction == 0
print(f"pixels in the mask: {int(pixels.sum())}; CCI pixels without any observation: {int(no_observations.sum())}")

for product in PRODUCTS_TO_RUN:
    print(f"\n{product}")
    # ---------------- 2. Soil moisture and rain as (months, pixels) ----------------
    soil = load_cube(product, mask)
    times = pd.DatetimeIndex(soil["time"].values)
    months = times.month.values
    soil_values = soil.values[:, pixels]

    rain_path, rain_variable, rain_label = RAIN_FILES[product]
    rain = xr.open_dataset(rain_path)[rain_variable].transpose("time", "lat", "lon")
    if not (pd.DatetimeIndex(rain["time"].values) == times).all():
        raise ValueError(f"{rain_label}: time axis different from the soil moisture one")
    if not np.allclose(rain["lat"].values, soil["lat"].values):
        raise ValueError(f"{rain_label}: grid different from the soil moisture one")
    rain_values = rain.values.astype("float64")[:, pixels]
    if rain_variable == "tp":
        days_in_month = times.days_in_month.values.astype("float64")
        rain_values = rain_values / days_in_month[:, None]       # mm per month -> mm/day

    # ---------------- 3. Anomalies, rain_3 and D ----------------
    soil_anomalies = monthly_anomalies(soil_values, months)
    rain_anomalies = monthly_anomalies(rain_values, months)
    rain_3 = mean_of_previous_months(rain_anomalies, 0, RAIN_MONTHS - 1)
    dryness = mean_of_previous_months(rain_anomalies, RAIN_MONTHS, RAIN_MONTHS + DRYNESS_MONTHS - 1)
    first = int(np.where(times == pd.Timestamp(FIRST_ANALYSIS_MONTH))[0][0])
    if first != RAIN_MONTHS + DRYNESS_MONTHS - 1:
        raise ValueError("the first analysis month does not match the 3 + 12 months needed before it")
    analysis_times = times[first:]
    print(f"   analysis months: {analysis_times[0]:%Y-%m} to {analysis_times[-1]:%Y-%m} ({len(analysis_times)})")

    # ---------------- 4. Steps 2, 3 and 5 for every pixel ----------------
    result = rain_response(soil_anomalies[first:], rain_3[first:], dryness[first:])
    n_done = int(np.isfinite(result["b"]).sum())
    print(f"   pixels computed: {n_done} of {int(pixels.sum())} (the others have no {rain_label} data)")

    # ---------------- 5. Back to maps and save ----------------
    lat = soil["lat"].values
    lon = soil["lon"].values
    output = xr.Dataset(coords={"time": analysis_times, "lat": lat, "lon": lon})
    for name in ["a", "b", "c0", "c", "c0_detrended", "c_detrended"]:
        values_map = np.full(pixels.shape, np.nan)
        values_map[pixels] = result[name]
        output[name] = (("lat", "lon"), values_map)
    series = {"residual": result["residual"], "rain_3": rain_3[first:], "dryness": dryness[first:]}
    for name in series:
        cube = np.full((len(analysis_times),) + pixels.shape, np.nan)
        cube[:, pixels] = series[name]
        output[name] = (("time", "lat", "lon"), cube)
    flag_map = np.zeros(pixels.shape, dtype="int8")
    flag_map[pixels] = no_observations.astype("int8")
    output["no_cci_observations"] = (("lat", "lon"), flag_map)

    output["a"].attrs = {"units": "m3 m-3", "long_name": "intercept of soil moisture anomaly vs rain_3"}
    output["b"].attrs = {"units": "m3 m-3 per mm/day", "long_name": "slope of soil moisture anomaly vs rain_3"}
    output["residual"].attrs = {"units": "m3 m-3", "long_name": "soil moisture anomaly - (a + b * rain_3)"}
    output["rain_3"].attrs = {"units": "mm/day", "long_name": f"{rain_label} rain anomaly, mean of the month and the 2 before"}
    output["dryness"].attrs = {"units": "mm/day", "long_name": f"{rain_label} rain anomaly, mean of the 12 months before rain_3 (D)"}
    for name in ["c", "c_detrended"]:
        output[name].attrs = {"units": "m3 m-3 per mm/day",
                              "long_name": "slope of residual vs D (> 0: worse response after dry periods)"}
    output["c_detrended"].attrs["note"] = "linear trend in time removed from residual and D before the fit"
    output["no_cci_observations"].attrs = {"long_name": "1 = CCI series 100 % gap-filled in 2010-2024 (81 pixels)"}
    output.attrs = {"product": product, "rain": rain_label, "script": "run_rain_response.py",
                    "method": "H4, method of 16-nov-2026"}

    # ---------------- 6. Checks ----------------
    b_values = result["b"][np.isfinite(result["b"])]
    print(f"   b: median {np.median(b_values):.4f} m3/m3 per mm/day; negative in {int((b_values < 0).sum())} pixels")
    residual_mean = np.nanmean(np.abs(np.nanmean(result["residual"], axis=0)))
    print(f"   mean of the residual per pixel (should be ~0): {residual_mean:.2e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"rain_response_{product}_2011-2024.nc"
    encoding = {}
    for name in output.data_vars:
        encoding[name] = COMPRESSION
    output.to_netcdf(path, encoding=encoding)
    print("   saved:", path)
