# 08_climate

Climate variables to compare with the soil moisture trends: E-OBS precipitation and temperature, ERA5-Land precipitation (to check E-OBS) and ESA CCI land surface temperature, burned area and water vapour. The logic is in the package `python_scripts/climate/`; the scripts are recipes, in five subfolders run in this order:

| Subfolder | What it holds |
|---|---|
| `01_download/` | Downloads (need internet) |
| `02_processing/` | Cut to the analysis grid, monthly means, regrid |
| `03_eobs_checks/` | Reliability of E-OBS: comparison with ERA5-Land and the station network |
| `04_stl/` | STL of the E-OBS monthly series and maps of the slope of the trend |
| `05_soil_moisture_vs_climate/` | Comparison of the climate variables with soil moisture |
| `06_rock_pca/` | ROCK PCA of the E-OBS standardized monthly anomalies |

Run from `CarpetaDeTrabajo`, e.g. `python python_scripts\08_climate\04_stl\run_stl_eobs.py`.

## Products

**E-OBS** ([surfobs.climate.copernicus.eu](https://surfobs.climate.copernicus.eu); Cornes et al. 2018, doi:10.1029/2017JD028200) is a daily grid interpolated from the station series of the ECA&D database. It uses no model and no satellite, so it is independent of ERA5-Land and of ESA CCI SM. Known limits (from the [E-OBS known issues](https://surfobs.climate.copernicus.eu/userguidance/known_issues_eobs.php) page):
- The station series are not homogenised and the number of stations changes in time: trends must be treated with caution.
- The 24-hour period of the daily precipitation is not the same in every country.
- E-OBS uses more series than the public (downloadable) ECA&D lists show (ECA&D e-mail, Nov 2026). In the E-OBS v34.0e station list, mainland Portugal has about 51 active rain gauges in 2010, 13-15 in 2011-2012, about 30 afterwards and 24 in 2023-2024 (see `03_eobs_checks/`).

Licence: non-commercial research and education; acknowledge E-OBS, the UERRA project, the Copernicus Climate Change Service and the ECA&D data providers.

**ERA5-Land precipitation** comes from the model, so it does not depend on the station network; it is used to check E-OBS (above all in Portugal). It is not independent of ERA5-Land soil moisture.

**ESA CCI** variables are read from the CEDA archive through OPeNDAP (`climate/esa_cci.py`), only inside the box of the analysis grid (35.75-44.0 N, 9.5 W-4.5 E), without downloading the global files. Open access, no account.

## 01_download

| Script | What it does | Output |
|---|---|---|
| `download_eobs.py` | E-OBS v34.0e, 0.25° regular grid, full period (1950 to June 2026), all of Europe: `rr` ensemble mean and spread, `tg` and `tx` ensemble mean, and the elevation file (about 3.1 GB). Resumable. | `Data/climate/eobs/` |
| `download_era5land_precip.py` | `total_precipitation`, 2010-2024, from `reanalysis-era5-land-monthly-means`, product type `monthly_averaged_reanalysis_by_hour_of_day` at 00:00 (the usual monthly product is wrong for accumulated variables from Sept 2022 to Feb 2024 and ECMWF does not replace it). One CDS request. | `Data/climate/era5_land/era5land_tp_monthly_00utc_2010_2024.nc` |
| `download_lst_cci.py` | LST_cci Multisensor IR CDR L3S v3.00, monthly, 0.01°, day and night (AATSR until Mar 2012, MODIS Terra Apr 2012-Nov 2018, SLSTR-B from Dec 2018): `lst`, `lst_uncertainty`, `n` (clear-sky observations), 825 × 1400 cells, one file per month. Resumable. | `Data/climate/esa_cci/lst/esacci_lst_iberia_001deg_<YYYYMM>.nc` |
| `download_fire_cci.py` | Fire_cci grid 0.25°, monthly: MODIS FireCCI51 v5.1 (2010-2022) and Sentinel-3 SYN v1.1 (2019-2024): `burned_area`, `standard_error`, `fraction_of_burnable_area`, `fraction_of_observed_area`; same grid as the analysis (33 × 56). | `Data/climate/esa_cci/fire/` (one file per product) |
| `download_water_vapour_cci.py` | Water_Vapour_cci TCWV-land L3 v4.2, monthly, 0.05° (ends Dec 2023): `tcwv`, `num_days_tcwv`, `tcwv_err`, `tcwv_ran`, 165 × 280 cells. | `Data/climate/esa_cci/water_vapour/esacci_tcwv_iberia_005deg_2010_2023.nc` |
| `download_admin_regions.py` | Natural Earth admin_1 units (1:10m, public domain) through cartopy, used for the Mediterranean region (`climate/regions.py`); lists the Spanish units. | cartopy data folder (outside the repository) |

LST and water vapour have gaps (clouds, no retrieval); going to 0.25° and the minimum number of observations are decided after looking at the gaps. How to join the two fire products is decided after comparing them in 2019-2022.

## 02_processing

| Script | What it does | Output |
|---|---|---|
| `crop_eobs.py` | Cuts each E-OBS file to the 0.25° analysis grid (33 × 56, the grid of the Iberia mask) and to 2010-2024. No regridding: the E-OBS grid points are the same as the CCI ones. Renames `latitude`/`longitude` to `lat`/`lon` and puts latitude from north to south. | `Data/climate/processed/eobs_<var>_daily_2010_2024.nc` |
| `make_eobs_monthly.py` | Monthly means of `rr`, `tg` and `tx` (`climate/monthly.py`). `rr` is the mean daily precipitation of the month in mm/day, not the monthly total, so that the length of the month and leap years do not enter the values (monthly total = value × days of the month). NaN if a day is missing (none is missing in the 981 pixels with data). | `Data/climate/processed/eobs_<var>_monthly_2010_2024.nc` |
| `make_eobs_rr_monthly_1991_2024.py` | Monthly means of `rr` for 1991-2024, in mm/day; checks that 2010-2024 is identical to the existing series. | `Data/climate/processed/eobs_rr_monthly_1991_2024.nc` |
| `process_era5land_precip.py` | ERA5-Land precipitation: m per day → mm per month (× 1000 × days of the month) and conservative regrid 0.1° → 0.25° (`preprocessing/regrid.py`). | `Data/climate/processed/era5land_tp_monthly_2010_2024.nc` |

Note on ERA5-Land: the value at 00:00 is the precipitation of the previous day. Whether the monthly mean covers the calendar month or is shifted by one day is not documented; the file labels every month with day 2 at 00 UTC, which suggests the calendar month (not confirmed). `process_era5land_precip.py` relabels each month with its first day.

## 03_eobs_checks

| Script | What it does | Output |
|---|---|---|
| `compare_precipitation.py` | E-OBS monthly totals, annual totals, regional means for Spain and Portugal, ratio E-OBS / ERA5-Land per year, and maps of the mean annual precipitation. | `figures/climate/precipitation/` |
| `plot_station_distance.py` | For each pixel of the mask and each year 2010-2024, the distance to the nearest rain gauge (rr) of the E-OBS v34.0e station list that is active in that year (`climate/stations.py`; idea from Fig. 1c of Overeem et al. 2024, doi:10.5194/hess-28-649-2024). Maps per year and a summary (median and 90th percentile per country, change map 2010 → 2012). | `figures/climate/eobs_stations/` |
| `compare_precipitation_by_station_distance.py` | E-OBS vs ERA5-Land by distance to the nearest rain gauge (near < 40 km, far 40-60 km, very far >= 60 km): annual ratio by group (worst year 2011-2024), change of the ratio since 2010 by the distance in each year (Portugal), and correlation of the monthly anomalies 2011-2024 (Pearson and Spearman). Only figures. | `figures/climate/precipitation/by_station_distance_*.png` |
| `make_eobs_station_flag.py` | Fixed flag of the mask pixels that are >= 60 km from every active rain gauge in at least one year of 2011-2024 (56 pixels, all in Portugal). Analyses with E-OBS precipitation are repeated with and without them. | `Data/climate/processed/eobs_far_from_stations_mask.nc` |

Order: after `02_processing/`, `compare_precipitation.py`, `plot_station_distance.py`, `compare_precipitation_by_station_distance.py`, then `make_eobs_station_flag.py`.

The station lists (`stations_info_<var>_v34.0e.txt`, every station used in E-OBS v34.0e, with start and stop dates, non-downloadable series included) were pointed to by the ECA&D team and are kept in `Data/climate/eobs/`. They have no information on gaps, so "active in a year" (the period touches the year) is optimistic.

## 04_stl

| Script | What it does | Output |
|---|---|---|
| `run_stl_eobs.py` | STL of the monthly `rr`, `tg` and `tx` on every pixel of the mask, with the same settings as soil moisture (periodic seasonal, not robust) and trend windows of 1, 3, 5 and 7 years. Precipitation enters as mm/day, not as SPI. Checks trend + seasonal + residual = series. The 19 pixels without E-OBS data stay NaN. | `Data/climate/processed/stl_results/eobs_<var>_monthly_stl_<N>y.nc` |
| `plot_eobs_stl_slopes.py` | Maps of the slope of the STL trend, as for soil moisture (`05_stl/plot_stl_slopes.py`): Theil-Sen and least squares × 2010-2024, 2011-2024 fit and STL recomputed without 2010; one map per window. Per decade: precipitation in mm per year per decade, temperature in °C per decade. Scale shared by the 6 figures of each variable (98th percentile of the absolute slope). Precipitation maps mark the 56 flagged pixels. | `figures/climate/stl_slopes/eobs_<var>_stl_trend_slopes_*.png` |

## 05_soil_moisture_vs_climate

All with the 5-year STL trend window and the 981 pixels of the mask with E-OBS data; descriptive only (no significance).

| Script | What it does | Output |
|---|---|---|
| `compare_slope_maps.py` | Spatial correlation (Pearson and Spearman, over the pixels) between the Theil-Sen slope map of each E-OBS variable and that of soil moisture (ERA5-Land, CCI), 2010-2024 and STL recomputed without 2010, with and without the flagged pixels; scatter of precipitation slope vs soil moisture slope. | `Data/climate/processed/slope_map_correlations_5y.csv`, `figures/climate/stl_slopes/slope_scatter_rr_vs_soil_moisture_5y.png` |
| `plot_slope_sign_agreement.py` | Each pixel classified by the direction of the two slopes (soil moisture vs precipitation or maximum temperature): both down, both up, or opposite (`climate/trends.py`). Two versions: sign only, and "flat" when either slope is below the 20th percentile of its absolute value (a data-dependent choice; meaningless for temperature, which warms almost everywhere). | `figures/climate/stl_slopes/slope_sign_agreement_5y_*.png` |
| `plot_regional_trend_curves.py` | Centred regional mean of the STL trend of soil moisture, precipitation (with and without flagged pixels), `tg` and `tx` in three regions (`climate/regions.py`): south (< 38.5 N without the Mediterranean region), Mediterranean (Catalonia, Valencian Community, Balearic Islands; nearest Natural Earth unit to each pixel centre) and north (>= 40 N). With 2010-2024 and STL recomputed without 2010; plus a map of the regions. | `figures/climate/regional_trends/` |
| `correlate_soil_moisture_climate.py` | Correlation in time, pixel by pixel, between the monthly anomalies 2011-2024 of soil moisture and of precipitation (same month and accumulated over 3 months) and maximum temperature (same month); Pearson and Spearman maps and regional medians, with and without the flagged pixels. | `figures/climate/correlations/`, `Data/climate/processed/soil_moisture_vs_eobs_anomaly_correlation_medians.csv` |
| `plot_trend_by_soil_moisture_cluster.py` | Pixels split by the Ward clusters of the soil moisture STL trend (same clustering as `06_clustering/plot_ward_clusters.py`, 3 clusters, ERA5-Land and CCI separately); for each cluster, the centred STL trend curves of soil moisture, precipitation (mm per year), `tg` and `tx`: every pixel (thin) and the cluster mean. Precipitation with all pixels and without the flagged ones. The clustering and the soil moisture panels use the 1000 pixels of the mask. Only figures. | `figures/climate/by_soil_moisture_cluster/` |
| `plot_thesis_figures.py` | Figures of the thesis (Section 4.4), same settings as the scripts above: direction of the slopes of soil moisture vs precipitation (2011-2024, STL recomputed, sign only, one row with both products), the slope scatter plot and the map with the smallest 20 % of the slopes in grey, and the 5-year trend curves of soil moisture, precipitation (all pixels) and `tx` by Ward group (groups of the 1-year trend, as in the clustering section), for 2010-2024 and with the STL recomputed on 2011-2024, with the group colours of the clustering figures of the thesis. | `figures/climate/thesis/` |
| `plot_long_soil_moisture_rain_by_cluster.py` | Soil moisture (ERA5-Land and CCI) and E-OBS precipitation of 1991-2024 by Ward cluster of the soil moisture trend (1-year window): hydrological-year bars (October-September) and STL trends with the 1- and 5-year windows, centred on 1991-2024. `CLUSTER_PERIOD` chooses the clusters: `"2010-2024"` or `"1991-2024"` (Ward recomputed on the long series; figures in the subfolder `clusters_1991_2024/`). Each product with its own clusters and with those of the other product. With `"1991-2024"` it also makes the thesis figures (Section 4.5 and Appendix A.1) and prints the overlap with the 2010-2024 clusters, the pairing of the clusters of the two products and the hydrological-year values. Needs the 1991-2024 STL (`05_stl/run_stl_1991_2024.py`). | `figures/climate/long_rain/[clusters_1991_2024/]`, `figures/climate/thesis/thesis_long_soil_moisture_*_1991_2024.png`, `figures/clustering/04_hierarchical/thesis_ward_groups_1y_2010_2024_vs_1991_2024.png` |
| `check_wet_year_runs_1950_2025.py` | How unusual the lack of wet years in the south-west since 2013/14 is: E-OBS precipitation of the south-western Ward group of 1991-2024 (1-year window) by hydrological year, 1950/51 to 2024/25 (whole E-OBS record). Threshold = wettest year of 2013/14-2023/24; prints the longest runs of years at or below it, with the groups of ERA5-Land (also without the 56 far pixels) and of CCI, and the number of active stations in the group (Section 4.5). About 30 s. | `Data/climate/processed/eobs_rr_hydrological_years_southwest_1951_2025.csv` |
| `check_east_group_years_1991_2024.py` | Whether soil moisture recovers in the eastern Ward group of 1991-2024 (1-year window) after 2013/14: yearly soil moisture anomalies of ERA5-Land and CCI and E-OBS precipitation by hydrological year, 1991/92 to 2023/24, with the groups of each product; prints the years below the mean since 2013/14 and the wettest years before and since (Section 4.5). About 1 min. | `Data/climate/processed/east_group_hydrological_years_1992_2024.csv` |
| `plot_long_rain_by_soil_moisture_cluster.py` | E-OBS precipitation of 1991-2024 by Ward cluster of the soil moisture trend (1-year window, 2010-2024): hydrological-year bars and 1-year STL trend, with and without the 56 flagged pixels. | `figures/climate/long_rain/rain_1991_2024_by_<product>_cluster_1y.png` |

`plot_regional_trend_curves.py` and `correlate_soil_moisture_climate.py` need the Natural Earth units (`01_download/download_admin_regions.py`).

## 06_rock_pca

| Script | What it does | Output |
|---|---|---|
| `make_eobs_anomalies.py` | Standardized monthly anomalies (`zanom`, as for soil moisture: minus the calendar-month climatology 2010-2024, divided by one standard deviation per pixel; `climate/monthly.py`) of `rr` (as it is, mm/day), `tg` and `tx`; and the Iberia mask without the 56 flagged pixels. | `Data/climate/processed/anomalies/` |
| `run_rockpca_eobs.py` | ROCK PCA with the same configuration as soil moisture (n_rot=20, n_pow=1, n_sig=100): `rr` with all pixels and without the flagged ones, `tg`, `tx`. Prints the components and the sigma check. | `Data/climate/processed/rock_pca_results/`, `figures/climate/rock_pca/` |
