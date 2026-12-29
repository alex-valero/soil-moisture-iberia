# Surface soil moisture trends in the Iberian Peninsula from satellite and reanalysis data

Code for the master's thesis (TFM, Master in Advanced Telecommunication Technologies, UPC). The work compares a satellite product (ESA CCI Soil Moisture, gap-filled) and a reanalysis (ERA5-Land) over the Iberian Peninsula, and uses the comparison to describe how surface soil moisture has evolved and what this evolution depends on.

1. **Spatio-temporal patterns** of each product, with ROCK PCA (rotated complex kernel PCA).
2. **Trends of 2010-2024**, with the STL decomposition and Theil-Sen slopes, and the regions they define (DBSCAN and Ward clustering). The series are extended to 1991-2024 to see how representative those trends are.
3. **Relation with other variables:** precipitation, temperature, land cover and soil texture.
4. **Reliability of the differences between the products:** homogeneity test of CCI at the dates of its sensor changes.

## Data

| Product | What it is | Resolution | Period |
|---|---|---|---|
| ESA CCI SM GAPFILLED v09.2 | Gap-free satellite soil moisture, daily | 0.25° | 2010-2024, extended to 1991-2024 |
| ERA5-Land `swvl1` | Reanalysis, 0-7 cm layer, hourly (monthly means for 1991-2009) | 0.1° (regridded to 0.25°) | 2010-2024, extended to 1991-2024 |

Study area: lat 35.8 to 43.9, lon -9.6 to 4.4 (Peninsula + Balearic Islands). A mask is then applied that keeps only Spain, Portugal, Andorra and Gibraltar (1000 pixels).

Variables used to interpret the soil moisture trends:

| Product | What it is | Resolution | Period |
|---|---|---|---|
| ESA CCI / C3S Land Cover and CORINE Land Cover | Land cover, yearly (CCI) and 2012/2018 (CORINE) | 300 m / 100 m | 2010-2022 / 2012, 2018 |
| E-OBS v34.0e | Daily precipitation and temperature interpolated from stations (ECA&D) | 0.25° (same grid as CCI) | 2010-2024 |
| ERA5-Land `total_precipitation` | Reanalysis precipitation, used to check E-OBS | 0.1° (regridded to 0.25°) | 2010-2024 |
| ESA CCI LST, Fire, Water Vapour | Land surface temperature, burned area, total column water vapour | 0.01° / 0.25° / 0.05° | 2010-2024 (water vapour to 2023) |
| SoilGrids 2.0 | Clay, sand and silt fractions of the 0-5 cm layer (ISRIC) | 250 m (Homolosine) | static |

**The data are not in the repository** (about 42 GB). The scripts expect this structure next to `python_scripts/`:

```
Data/
├── SM/
│   ├── cci_gapfilled/      CCI daily files, one subfolder per year (2010..2024)
│   ├── era5_land_SM/       era5land_sm_YYYYMM.nc (downloaded by 01_download)
│   └── processed/          every NetCDF the scripts produce
├── land_cover/
│   ├── cci_lc/             cci_lc_YYYY.nc (downloaded by 07_land_cover)
│   └── corine/             clc2012/, clc2018/, cha2012_2018/ (downloaded by 07_land_cover)
├── climate/
│   ├── eobs/               full E-OBS files and station lists (downloaded by 08_climate)
│   ├── era5_land/          ERA5-Land monthly precipitation (downloaded by 08_climate)
│   ├── esa_cci/            lst/, fire/, water_vapour/ cut to Iberia (downloaded by 08_climate)
│   └── processed/          climate variables on the 0.25° grid, stl_results/
├── soil/
│   └── soilgrids/          SoilGrids 2.0 texture cut to Iberia, and its tiles (downloaded by 09_soil)
└── indices/                climate indices (e.g. NAO)
```

The figures go to `figures/` at the project root (they are not data), with one subfolder per analysis (`rock_pca/`, `stl/`, `clustering/`, `land_cover/`, `climate/`…). They are not in the repository either.

## Code structure

```
python_scripts/
├── config.py               ALL project paths (derived automatically from the folder location)
├── 01_download/            estimate and download ERA5-Land from the CDS
├── 02_preprocessing/       cropping, daily means, ERA5-Land -> CCI grid regridding, verification
├── 03_masks_aggregation/   masks, monthly/dekad aggregation and anomalies
├── 04_rock_pca/            running and interpreting ROCK PCA (+ exploratory notebook)
├── 05_stl/                 STL decomposition (per-pixel exploration and full map)
├── 06_clustering/          grouping pixels by their STL trend (DBSCAN, common signal, Ward)
├── 07_land_cover/          download of ESA CCI / C3S land cover and CORINE, native maps, fractions, trend by land cover, land cover change
├── 08_climate/             climate variables, in subfolders: 01_download, 02_processing, 03_eobs_checks,
│                           04_stl, 05_soil_moisture_vs_climate, 06_rock_pca
├── 09_soil/                soil properties (SoilGrids 2.0 texture) for the soil-type hypothesis
├── climate/                package: monthly totals and means, ESA CCI reading, E-OBS stations, regions, trends and figures
├── clustering/             package: curves, distances, DBSCAN, Ward, gap statistic, ERA5-CCI matching and figures
├── land_cover/             package: reading of land cover maps, class percentages and figures
├── preprocessing/          package: conservative regridding
├── soil/                   package: SoilGrids download and aggregation, texture terciles, response of soil moisture to rain after dry periods
├── rock_pca/               package: ROCK PCA pipeline and figures (the algorithm itself is not included, see its README)
├── stl_tools/              package: STL, diagnostics, pixel selection, slopes and figures
└── tests/                  tests with synthetic data (they do not need the TFM data)
tools/
└── strip_notebook_outputs.py   git filter that strips notebook outputs on commit
```

Numbered folders contain **scripts that are run**. Folders without a number are **packages** with the logic those scripts import. Each folder has its own README.

## Execution order

All commands are run from the project root, with the environment activated.

| Step | Script | Produces (NetCDF in `Data/SM/processed/`; paths starting with `figures/` are at the project root) |
|---|---|---|
| 1 | `01_download/download_era5land_sm.py` | `Data/SM/era5_land_SM/*.nc` (180 months) |
| 2 | `02_preprocessing/process_cci.py` | `daily/cci_sm_iberia_2010_2024.nc` |
| 3 | `02_preprocessing/process_era5land.py` | `daily/era5land_sm_iberia_2010_2024.nc` |
| 4 | `02_preprocessing/regrid_era5land_to_cci.py` | `daily/..._regridded_025deg.nc` |
| 5 | `02_preprocessing/verify_outputs.py`, `plot_regrid_comparison.py` | checks and figure |
| 6 | `03_masks_aggregation/check_valid_data_mask.py` | `masks/valid_data_fraction.nc` |
| 7 | `03_masks_aggregation/make_iberia_mask.py` | `masks/iberia_mask.nc` |
| 8 | `03_masks_aggregation/aggregate_temporal.py` | `aggregated/monthly/`, `aggregated/dekad/` |
| 9 | `03_masks_aggregation/make_anomalies.py` | `aggregated/monthly_anomalies/` |
| 10 | `04_rock_pca/run_rockpca_anomalias.py` | `rock_pca_results/` + figures |
| 11 | `04_rock_pca/analisis_resultados_rockpca.py`, `interpretacion_zanom.py` | analysis figures |
| 12 | `05_stl/run_stl_exploracion.py` | `figures/stl/01_exploracion/` |
| 13 | `05_stl/run_stl_completo.py` | `stl_results/` |
| 14 | `05_stl/plot_stl_slopes.py` | `figures/stl/02_slopes/` |
| 15 | `04_rock_pca/run_rockpca_stl.py` | `rock_pca_results/stl/` + `figures/rock_pca/07_stl/` |
| 16 | `06_clustering/plot_k_distance.py`, `run_dbscan.py` | `figures/clustering/01_k_distance/`, `02_dbscan/` |
| 17 | `06_clustering/plot_common_signal.py` | `figures/clustering/03_common_signal/` |
| 18 | `06_clustering/plot_dendrograms.py`, `plot_ward_clusters.py` | `figures/clustering/04_hierarchical/` |
| 19 | `07_land_cover/download_cci_lc.py`, `download_corine.py` | `Data/land_cover/cci_lc/`, `Data/land_cover/corine/` |
| 20 | `07_land_cover/plot_native_maps.py` | `figures/land_cover/01_native_maps/` |
| 21 | `07_land_cover/compute_fractions.py` | `land_cover/{cci_lc_fractions_2010_2022, corine_fractions_2012_2018}.nc` |
| 22 | `07_land_cover/plot_group_fractions.py` | `figures/land_cover/02_group_fractions/` |
| 23 | `07_land_cover/plot_trend_by_land_cover.py` | `figures/land_cover/03_trend_by_group/` |
| 24 | `07_land_cover/plot_land_cover_change.py` | `figures/land_cover/04_change/` |
| 25 | `08_climate/01_download/*.py` (needs internet) | `Data/climate/{eobs, era5_land, esa_cci}/` |
| 26 | `08_climate/02_processing/crop_eobs.py`, `make_eobs_monthly.py`, `process_era5land_precip.py` | `Data/climate/processed/` |
| 27 | `08_climate/03_eobs_checks/*.py` | `figures/climate/{precipitation, eobs_stations}/`, `Data/climate/processed/eobs_far_from_stations_mask.nc` |
| 28 | `08_climate/04_stl/run_stl_eobs.py`, `plot_eobs_stl_slopes.py` | `Data/climate/processed/stl_results/`, `figures/climate/stl_slopes/` |
| 29 | `08_climate/05_soil_moisture_vs_climate/*.py` | `figures/climate/{stl_slopes, regional_trends, correlations, by_soil_moisture_cluster}/` and two CSV in `Data/climate/processed/` |
| 30 | `08_climate/06_rock_pca/make_eobs_anomalies.py`, `run_rockpca_eobs.py` | `Data/climate/processed/{anomalies, rock_pca_results}/`, `figures/climate/rock_pca/` |
| 31 | `09_soil/download_soilgrids.py` (needs internet), `aggregate_soilgrids.py`, `plot_trend_by_texture.py`, `run_rain_response.py`, `plot_rain_response.py` | `Data/soil/soilgrids/`, `soil/`, `figures/soil/` |

The order inside each `08_climate` subfolder is in [`python_scripts/08_climate/README.md`](python_scripts/08_climate/README.md).

Example:

```
python python_scripts\02_preprocessing\process_cci.py
```

To check which folders the project points to: `python python_scripts\config.py`. It prints each path and whether it exists.

## Installation

```
python -m venv .virtenv
.virtenv\Scripts\activate
pip install -r requirements.txt
pip install pytest joblib     # optional: tests and parallel STL
```

Once per clone, so that notebooks are committed **without outputs** (your local copy keeps them):

```
git config filter.stripoutput.clean ".virtenv/Scripts/python.exe tools/strip_notebook_outputs.py"
git config filter.stripoutput.smudge cat
```

- Downloading ERA5-Land (soil moisture and precipitation) and CCI land cover requires `~/.cdsapirc` with the [CDS](https://cds.climate.copernicus.eu/) key. Downloading CORINE requires a CLMS service key in `~/.clms_service_key.json` (see [`07_land_cover/README.md`](python_scripts/07_land_cover/README.md)). E-OBS, the ESA CCI variables (OPeNDAP, CEDA), Natural Earth and SoilGrids need no account. The keys **never** go in the repository.
- Tests: `pytest python_scripts/tests`.

## Paths

No script contains absolute paths: they all come from [`python_scripts/config.py`](python_scripts/config.py), which derives them from its own location. If the data live elsewhere, they can be changed without editing code through environment variables:

- `ROCK_DATA`: the `Data` folder.
- `ROCK_BASE`: the `Data/SM/processed` folder.

## Methodological notes

- Regridding goes from fine to coarse (ERA5-Land onto the CCI grid), is conservative (area-weighted), is implemented by hand to avoid depending on xESMF, and excludes NaN.
- Two daily ERA5-Land variables are kept: the daily mean and the value at 00:00 UTC, which is the instant comparable with CCI.
- In CCI, the `time_coverage_start/end` attributes of each file do not match the actual date. The `time` coordinate, which is correct, is used.
- The trends are descriptive (Theil-Sen slopes of the STL trend), without a formal significance test.
