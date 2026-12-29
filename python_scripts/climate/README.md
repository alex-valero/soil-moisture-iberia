# climate: climate variables and their comparison with soil moisture

Functions used by the scripts in [`../08_climate/`](../08_climate/). Import the modules directly, e.g. `from climate.monthly import monthly_means_from_daily`.

| Module | Content |
|---|---|
| `precipitation.py` | Monthly totals from daily values (`monthly_totals_from_daily`, NaN if a day is missing) and from ERA5-Land mean daily metres, annual totals, regional means and ratios, `common_pixels`, `monthly_anomalies` (minus the calendar-month climatology, as `anom`) and `correlation_maps` (Pearson and Spearman in time, pixel by pixel). |
| `monthly.py` | `monthly_means_from_daily` (E-OBS `rr` in mm/day, `tg`, `tx`; NaN if a day is missing). |
| `esa_cci.py` | Reading of ESA CCI files from CEDA through OPeNDAP, cut to the box of the analysis grid (`read_iberia_box`, `check_box`, `remote_file_exists`). |
| `stations.py` | E-OBS station list of a version (`read_station_list`), stations active in a year, great-circle distance, distance from each pixel to the nearest active station by year, worst year, distance classes. |
| `regions.py` | Regions south, Mediterranean (Catalonia, Valencian Community, Balearic Islands, from Natural Earth admin_1; nearest unit to each pixel centre) and north (`read_admin_units`, `nearest_unit_names`, `region_masks`). |
| `trends.py` | Slope maps of the STL trend with 2010 and with the STL recomputed without 2010 (`slopes_for_both_periods`), `flat_limit` and `sign_agreement_classes` (direction of two slopes in each pixel). |
| `compare.py` | `spatial_correlation` of two maps over a set of pixels (Pearson and Spearman). |
| `plots_common.py` | `draw_map_background` (coastlines, borders and title of an Iberia map panel). |
| `plots_eobs_checks.py` | Figures of `03_eobs_checks`: annual series and maps E-OBS vs ERA5-Land, station distance maps and summary, ratio by distance group, ratio change, correlation maps. |
| `plots_soil_moisture_vs_climate.py` | Figures of `04_stl` and `05_soil_moisture_vs_climate`: slope maps by window, slope scatter, region map, regional trend curves, correlation grid, sign agreement maps. |

Tests: `python_scripts/tests/test_climate.py` (synthetic data).
