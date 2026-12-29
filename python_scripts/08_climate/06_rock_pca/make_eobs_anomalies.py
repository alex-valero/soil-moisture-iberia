"""
Standardized monthly anomalies (zanom) of the E-OBS monthly series (precipitation rr, mean temperature
tg, maximum temperature tx), as those of soil moisture (03_masks_aggregation/make_anomalies.py), to be
the input of ROCK PCA.

    zanom = (value - mean of the same calendar month 2010-2024) / one standard deviation per pixel
(the standard deviation of its own anomalies, not one per month). Precipitation enters as it is
(mm/day), without transformation (decided on 10-nov-2026).

It also saves the Iberia mask without the 56 pixels far from every rain gauge
(03_eobs_checks/make_eobs_station_flag.py), used to repeat the ROCK PCA of precipitation without them.

Checks: 180 months, the mean of the anomalies of each calendar month is 0, the standard deviation of
each pixel's zanom is 1, and the pixels with data are the 981 of the mask with E-OBS data.

Output:
    Data\\climate\\processed\\anomalies\\eobs_{rr,tg,tx}_monthly_zanom.nc
    Data\\climate\\processed\\anomalies\\iberia_mask_without_far_from_stations.nc

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\06_rock_pca\\make_eobs_anomalies.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.monthly import standardized_monthly_anomalies  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["rr", "tg", "tx"]
N_MONTHS = 180
N_PIXELS_WITH_DATA = 981
FLAG_PATH = config.CLIMATE_PROCESSED / "eobs_far_from_stations_mask.nc"
MASK_WITHOUT_FLAGGED_PATH = config.CLIMATE_ANOMALIES / "iberia_mask_without_far_from_stations.nc"
ENCODING = {"zlib": True, "complevel": 4}

config.CLIMATE_ANOMALIES.mkdir(parents=True, exist_ok=True)
mask = load_mask()

# ---------------- 1. zanom of each variable ----------------
for var in VARIABLES:
    with xr.open_dataset(config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc") as ds:
        monthly = apply_mask(ds[var].astype("float64").load(), mask)
        units = ds[var].attrs["units"]
    zanom, std_per_pixel = standardized_monthly_anomalies(monthly)

    # checks
    assert zanom.sizes["time"] == N_MONTHS
    with_data = np.isfinite(zanom.values).all(axis=0)
    assert int(with_data.sum()) == N_PIXELS_WITH_DATA, int(with_data.sum())
    assert np.all(with_data | ~np.isfinite(zanom.values).any(axis=0)), "a pixel has data only in some months"
    mean_by_month = zanom.groupby("time.month").mean("time").values
    assert np.nanmax(np.abs(mean_by_month)) < 1e-9
    assert np.allclose(zanom.std("time").values[with_data], 1.0)
    print(f"{var}: std of the anomalies per pixel ({units}): min {float(std_per_pixel.min()):.3f}, "
          f"median {float(std_per_pixel.median()):.3f}, max {float(std_per_pixel.max()):.3f}")

    # save (variable named as in the monthly file, time dimension "time", for RockPCARun)
    out = zanom.rename(var).to_dataset()
    out[var].attrs = {"long_name": "monthly anomaly divided by one standard deviation per pixel",
                      "units": "1"}
    out.attrs = {"source": f"eobs_{var}_monthly_2010_2024.nc ({units})",
                 "processing": "calendar-month climatology 2010-2024 removed per pixel, then divided by the "
                               "standard deviation of the pixel's anomalies (as zanom of soil moisture)",
                 "mask_applied": "iberia_mask (n=1000); 19 pixels without E-OBS data are NaN"}
    path = config.CLIMATE_ANOMALIES / f"eobs_{var}_monthly_zanom.nc"
    out.to_netcdf(path, encoding={var: ENCODING})
    print("  saved:", path)

# ---------------- 2. Iberia mask without the flagged pixels ----------------
flagged = xr.open_dataset(FLAG_PATH)["far_from_stations"].values == 1
mask_without = (mask.values & ~flagged).astype("int8")
mask_dataset = xr.Dataset({"iberia_mask": (("lat", "lon"), mask_without)},
                          coords={"lat": mask["lat"].values, "lon": mask["lon"].values})
mask_dataset["iberia_mask"].attrs = {"long_name": "Iberia mask without the pixels far from every rain gauge",
                                     "flag_values": "1 = used, 0 = not used"}
mask_dataset.to_netcdf(MASK_WITHOUT_FLAGGED_PATH)
print(f"mask without flagged pixels: {int(mask_without.sum())} pixels; saved: {MASK_WITHOUT_FLAGGED_PATH}")
