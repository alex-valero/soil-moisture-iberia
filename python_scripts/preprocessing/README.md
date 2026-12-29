# preprocessing: conservative regridding

Used by [`../02_preprocessing/regrid_era5land_to_cci.py`](../02_preprocessing/) (ERA5-Land soil moisture) and [`../08_climate/02_processing/process_era5land_precip.py`](../08_climate/02_processing/) (ERA5-Land precipitation), both from 0.1° to the 0.25° CCI grid.

| Module | Content |
|---|---|
| `regrid.py` | `cell_edges` (cell edges from the centres), `overlap_weights_1d` (fraction of each source cell inside each target cell, in one dimension) and `conservative_regrid` (area-weighted mean, separable in latitude and longitude, NaN-aware: cells without data are left out of the weighted mean). Implemented by hand to avoid depending on xESMF/ESMF. |

Tests: `python_scripts/tests/test_climate.py` (`test_conservative_regrid_keeps_constant_and_mean`).
