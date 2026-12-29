"""
STL of the monthly soil moisture of 1991-2024 (long series, hypothesis H2; decided on
18-nov-2026), ERA5-Land and CCI GAPFILLED, with the same settings as run_stl_completo.py (periodic seasonal,
not robust) and trend windows of 1 and 5 years (13 and 61 months).

Input, masked to the 1000 pixels of Iberia:
    aggregated/monthly/era5_monthly_1991_2024.nc   variable swvl1  (process_era5land_sm_monthly.py)
    aggregated/monthly/cci_monthly_1991_2024.nc    variable sm     (process_cci_monthly_1991_2024.py)
The 2010-2024 STL files are not touched. A result that already exists is skipped.

Note: the periodic seasonal part is the mean of each calendar month over the whole period, so the
1991-2024 decomposition is not exactly the 2010-2024 one in the common years.

Output:
    Data\\SM\\processed\\stl_results\\{era5,cci}_monthly_1991_2024_stl_{1,5}y.nc   (trend, seasonal, resid)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\05_stl\\run_stl_1991_2024.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from stl_tools.data import apply_mask, load_mask  # noqa: E402
from stl_tools.decompose import stl_cube, trend_window_from_years  # noqa: E402
from stl_tools.results import save_stl_cube, stl_attributes, verify_stl_cube  # noqa: E402

# ---------------- settings ----------------
INPUTS = {
    "era5": (config.MONTHLY_DIR / "era5_monthly_1991_2024.nc", "swvl1"),
    "cci": (config.MONTHLY_DIR / "cci_monthly_1991_2024.nc", "sm"),
}
TREND_WINDOWS_YEARS = [1, 5]

# ---------------- steps ----------------
mask = load_mask()
for product in INPUTS:
    input_path, variable = INPUTS[product]
    cube = None
    for years in TREND_WINDOWS_YEARS:
        path = config.STL_RESULTS_DIR / f"{product}_monthly_1991_2024_stl_{years}y.nc"
        if path.exists():
            print(f"{path.name}: already done")
            continue
        if cube is None:
            cube = xr.open_dataset(input_path)[variable].astype("float64").load()
            cube = apply_mask(cube, mask)
            n_nan_inside = int(np.isnan(cube.values[:, mask.values]).sum())
            if n_nan_inside > 0:
                raise ValueError(f"{product}: {n_nan_inside} NaN values inside the mask (STL does not accept gaps)")
        trend_window = trend_window_from_years(years)
        decomposition = stl_cube(cube, trend_window)
        verify_stl_cube(decomposition, cube)
        attributes = stl_attributes(product, years, trend_window)
        attributes["title"] = f"STL of monthly {product} 1991-2024, trend window {attributes['window']}"
        attributes["source_file"] = input_path.name
        decomposition.attrs = attributes
        print("saved:", save_stl_cube(decomposition, str(path)))
