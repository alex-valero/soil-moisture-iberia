# 04_rock_pca: running and interpreting ROCK PCA

The logic is in the [`../rock_pca/`](../rock_pca/) package. This folder only holds scripts that use it.

| File | What it does |
|---|---|
| `rock_pca_exploration.ipynb` | Interactive exploration: 4 runs (ERA5/CCI × monthly/dekad) and comparison between products. |
| `run_rockpca_anomalias.py` | ROCK PCA on the monthly anomalies (`anom` and `zanom`), with a check of the sigma choice. Run after `make_anomalies.py`. |
| `analisis_resultados_rockpca.py` | Trend figures (Theil-Sen + Kendall **without** autocorrelation correction, so only indicative), annual mode and per-region figures. |
| `run_rockpca_stl.py` | ROCK PCA on the STL components (`trend` and `resid`) of each window (1, 3, 5 and 7 years), with the same configuration as the anomalies and no standardization (`rock()` only removes each pixel's mean). Saves to `rock_pca_results/stl/` (with a `summary.csv`) and the figures to `figures/rock_pca/07_stl/`. Run after `05_stl/run_stl_completo.py`. |
| `interpretacion_zanom.py` | Interpretation of the components: contribution of each component to each pixel and relation with the NAO index. The figures to draw are chosen in `FIGURES_TO_MAKE` at the top of the script; the step `compare` only prints the ERA5-Land vs CCI correlations of the components (maps and time series) and the trend each component contributes; the step `thesis` draws the English 2 x 2 version of the C3 figure (`06_interpretacion/cci_c3_vs_trend.png`, slopes in std per decade). |
| `plot_original_series_seasonality.py` | Figure of ROCK PCA on the original monthly series (with the seasonal cycle): explained variance of each component coloured by its dominant period, and the time series of component 0 of both products. Reads the saved results, recomputes nothing. Output: `figures/rock_pca/01_mensual_original/original_series_variance_by_period.png`. |
| `plot_zanom_common_modes.py` | Thesis figure: components C0-C2 of the `zanom` ROCK PCA of ERA5-Land and CCI side by side (real part of the spatial pattern and time series), with their correlations. Output: `figures/rock_pca/02_mensual_zanom/zanom_common_modes_era5_cci.png`. |

The scripts have no command-line options: the settings are constants at the top of each one.

Configuration of the TFM monthly runs: `n_rot=20`, `n_pow=1` (Varimax), `n_sig=100`, with exclusion of degenerate sigmas.

**Notebook:** committed to git without outputs (filter `tools/strip_notebook_outputs.py`, see the main README). Your local copy keeps the figures.
