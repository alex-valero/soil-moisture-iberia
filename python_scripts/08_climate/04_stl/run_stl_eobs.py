"""
STL of the monthly E-OBS series (precipitation rr, mean temperature tg, maximum temperature tx) on all
pixels of the Iberia mask, with the same settings as the soil moisture (05_stl/run_stl_completo.py):
periodic seasonal component, robust = no, trend windows of 1, 3, 5 and 7 years (13, 37, 61, 85 months).

Precipitation enters as it is (mean daily rate of the month, mm/day), not as SPI (decided on 10-nov-2026). The 19 pixels of the mask without E-OBS data stay NaN.

For each variable and window it checks that trend + seasonal + residual reproduces the monthly series
(it stops with an error otherwise) and saves one NetCDF file (one file per variable and window):
    Data\\climate\\processed\\stl_results\\eobs_{rr,tg,tx}_monthly_stl_{1,3,5,7}y.nc
    (variables trend, seasonal, resid, in the units of the monthly series)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\04_stl\\run_stl_eobs.py
"""
import sys
from pathlib import Path

import statsmodels
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.decompose import describe_settings, stl_cube, trend_window_from_years, window_name  # noqa: E402
from stl_tools.results import save_stl_cube, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["rr", "tg", "tx"]
UNITS = {"rr": "mm/day", "tg": "Celsius", "tx": "Celsius"}
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
N_JOBS = 1   # pixels decomposed in parallel (1 = one after another; more than 1 needs joblib)

# ---------------- steps ----------------
mask = load_mask()
for var in VARIABLES:
    source_path = config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc"
    with xr.open_dataset(source_path) as ds:
        cube = ds[var].astype("float64").load()
    cube = apply_mask(cube, mask)            # NaN outside the mask (France, North Africa, sea)

    for years in TREND_WINDOWS_YEARS:
        trend_window = trend_window_from_years(years)          # e.g. 5 years -> 61 months
        decomposition = stl_cube(cube, trend_window, n_jobs=N_JOBS)
        verify_stl_cube(decomposition, cube)                    # stops if the sum is not the original

        decomposition.attrs = {
            "stl_params": describe_settings(trend_window),
            "window": window_name(years),
            "title": f"STL of monthly E-OBS {var} 2010-2024, trend window {window_name(years)}",
            "variable": var,
            "source_file": source_path.name,
            "mask": "iberia_mask (n=1000; 19 pixels without E-OBS data are NaN)",
            "stl_period": 12,
            "stl_seasonal": "periodic",
            "stl_trend_window_months": int(trend_window),
            "stl_trend_window_years": float(years),
            "stl_robust": 0,
            "stl_low_pass": "default",
            "implementation": f"statsmodels {statsmodels.__version__} STL; 'periodic' = window 10n+1, "
                              "degree 0, seasonal = mean per month, residual recomputed",
            "components": "trend + seasonal + resid = original monthly series",
        }
        path = config.CLIMATE_STL_RESULTS / f"eobs_{var}_monthly_stl_{years:g}y.nc"
        save_stl_cube(decomposition, str(path), units=UNITS[var])
        n_pixels = int(decomposition["trend"].notnull().all("time").sum())
        print(f"saved: {path}  ({n_pixels} pixels)")
