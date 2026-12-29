"""
STL on ALL pixels of the Iberia mask (ERA5-Land and CCI GAPFILLED), for several trend windows.

For each product and window it decomposes every pixel, checks that trend + seasonal + residual
reproduces the original series (it stops with an error otherwise) and saves one NetCDF file:
    Data\\SM\\processed\\stl_results\\{era5,cci}_monthly_stl_{1,3,5,7}y.nc   (variables trend, seasonal, resid)
It prints only the files written.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\run_stl_completo.py
"""
import sys
from pathlib import Path

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
from stl_tools.data import load_cube, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.results import save_stl_cube, stl_attributes, stl_result_path, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
N_JOBS = 1   # pixels decomposed in parallel (1 = one after another; more than 1 needs joblib)

# ---------------- steps ----------------
mask = load_mask()
for product in PRODUCTS_TO_RUN:
    cube = load_cube(product, mask)        # monthly soil moisture, (time, lat, lon)
    for years in TREND_WINDOWS_YEARS:
        trend_window = trend_window_from_years(years)          # e.g. 5 years -> 61 months
        decomposition = stl_cube(cube, trend_window, n_jobs=N_JOBS)
        verify_stl_cube(decomposition, cube)                    # stops if the sum is not the original
        decomposition.attrs = stl_attributes(product, years, trend_window)
        path = save_stl_cube(decomposition, stl_result_path(product, years))
        print("saved:", path)
