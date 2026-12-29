# 02_preprocessing: from raw data to daily series on a common grid

Run in this order:

| Script | Input | Output (`Data/SM/processed/daily/`) |
|---|---|---|
| `process_cci.py` | 5479 CCI daily files | `cci_sm_iberia_2010_2024.nc` (`sm`, `sm_original`, `gapmask`...) |
| `process_era5land.py` | 180 hourly monthly files | `era5land_sm_iberia_2010_2024.nc` (hourly `swvl1` + `swvl1_daily_mean` and `swvl1_daily_00utc`) |
| `regrid_era5land_to_cci.py` | the two above | `era5land_sm_iberia_2010_2024_regridded_025deg.nc` |
| `verify_outputs.py` | the daily NetCDF files | checks printed to screen |
| `plot_regrid_comparison.py` | the three NetCDF files | `figures/regrid_comparison.png` (project root) |
| `process_cci_monthly_1991_2024.py` | CCI daily files 1991-2010 and the existing monthly series 2010-2024 | `aggregated/monthly/cci_monthly_1991_2024.nc` (`sm`, `gapmask`), same method as 2010-2024. Recomputes 2010 as a check before joining. Slow. |
| `process_era5land_sm_monthly.py` | ERA5-Land monthly files 1991-2024 | `aggregated/monthly/era5_monthly_1991_2024.nc`: conservative regrid to 0.25°, checked against `era5_monthly.nc` |
| `plot_cci_sensor_periods.py` | none (dates written in the script) | `figures/stl/03_long_series/cci_sensor_periods_tested_1991_2024.png`: CCI v9.1 sensor change dates that are tested for breaks, after joining periods shorter than 12 months |
| `check_cci_vs_era5_1991_2024.py` | monthly CCI and ERA5-Land 1991-2024 | `figures/stl/03_long_series/cci_vs_era5_standardized_anomalies_1991_2024.png`: standardized anomalies of both products by region (south, Mediterranean, north), their difference and the observed fraction. Exploratory: its vertical lines are approximate dates; the thesis figure comes from `plot_homogeneity_thesis_figures.py`. |
| `run_break_test_cci_vs_era5.py` | monthly CCI and ERA5-Land soil moisture 1991-2024, Ward clusters | Break test of CCI against ERA5-Land at the CCI sensor change dates (Preimesberger et al. 2021; `preprocessing/homogeneity.py`), per pixel and for the mean of each Ward cluster. `CLUSTER_PERIOD` chooses the clusters (2010-2024 or 1991-2024; with 1991-2024 the outputs get the suffix `_clusters1991_2024` and the figures go to `clusters_1991_2024/`). Output: `Data/SM/processed/homogeneity/break_test_cci_vs_era5_1991_2024_{pixels,clusters}<suffix>.{nc,csv}` and `figures/stl/03_long_series/break_test/`; it does not overwrite existing files. |
| `check_break_test_robustness.py` | monthly CCI and ERA5-Land 1991-2024, their STL and the pixel results of `run_break_test_cci_vs_era5.py` (suffix `_clusters1991_2024`) | Checks for Section 4.6: separation of the products since 2014 in the pixels without any break, and the smallest drop that the group test would detect around 2014 (also at March 2014, arrival of GPM), and the drying of CCI without the pixels with breaks (change since 2014 and slope of 2010-2024). `homogeneity/check_separation_pixels_without_breaks.csv`, `check_group_test_sensitivity.csv` and `check_drying_pixels_without_breaks.csv` |
| `plot_homogeneity_thesis_figures.py` | monthly CCI and ERA5-Land 1991-2024, their 1-year STL of 1991-2024 and the results of `run_break_test_cci_vs_era5.py` (suffix `_clusters1991_2024`) | Thesis figures of Section 4.6: yearly difference of the standardized anomalies (CCI minus ERA5-Land) by Ward group of 1991-2024, with the 13 tested dates; the break test by group (table) and per pixel. Prints the differences and the CCI observed fraction by group and period, and the % of pixels with a level break by group. Output: `figures/stl/03_long_series/` and `figures/stl/03_long_series/break_test/clusters_1991_2024/` (files `thesis_*`); nothing in `Data/`. |

Why it is done this way:

- **Fine-to-coarse regridding** (0.1° to 0.25°): no spatial detail that CCI does not have is invented.
- **Hand-made conservative regridding.** Both grids are regular in lat/lon, so the 2D problem splits into two 1D problems. This avoids xESMF, which is very hard to install on Windows. Cells without data are excluded from the weighted mean.
- **Two daily ERA5-Land variables:** the daily mean and the value at 00:00 UTC. The latter is the one compared, at the same instant, with the daily CCI observation.
- **The daily variables use the `day` dimension and the hourly one `valid_time`.** If they shared a name, xarray would misalign them.
- **Lazy computation with dask.** The heavy computation happens when writing the NetCDF, which is why the progress bar is there. If `regrid_era5land_to_cci.py` runs out of RAM, lower `CHUNK_DAYS` (e.g. to 100).
