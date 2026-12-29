# 05_stl: STL decomposition (trend + seasonality + residual)

The logic is in the [`../stl_tools/`](../stl_tools/) package. Each script is a short recipe: the settings are constants at the top (windows, products, pixels…) and the steps follow in order. To change a setting, edit the constant; there are no command-line options.

| Script | What it does | Output (NetCDF in `Data/SM/processed/`; `figures/` is at the project root) |
|---|---|---|
| `run_stl_exploracion.py` | Phase 1. STL on 5 reference pixels, with trend windows of 1, 3, 5 and 7 years, to **understand** the method. They are 3 regions (North, Centre and South) plus 2 chosen from the CCI `gapmask`: the one that loses the most observations in 2015-2019 and the one with the fewest real observations. | `figures/stl/01_exploracion/` (figures + `diagnosticos.csv`) |
| `run_stl_completo.py` | STL on **all** pixels of the mask. Before saving, it checks that trend + seasonal + residual reproduce the original series. | `stl_results/{era5,cci}_monthly_stl_{1,3,5,7}y.nc` |
| `run_stl_1991_2024.py` | STL of the long series (1991-2024) on all pixels, with windows of 1 and 5 years. Skips the results that already exist. | `stl_results/{era5,cci}_monthly_1991_2024_stl_{1,5}y.nc` |
| `plot_stl_slopes.py` | Maps of the slope of the STL trend in each pixel (Theil-Sen and least squares), for the 4 windows, with and without 2010, next to the slope contributed by component 3 of CCI `zanom`. | `figures/stl/02_slopes/` |
| `plot_stl_slopes_1991_2024.py` | Theil-Sen slope of the STL trend of the long series (1991-2024, windows of 1 and 5 years), measured on the same STL for 1991-2024, 1991-2009 and 2010-2024; one row per product, one colour scale for all maps. Also the thesis figure (5-year window, Section 4.5). Needs `run_stl_1991_2024.py`. | `figures/stl/03_long_series/` |
| `plot_mean_difference_1991_2024.py` | Mean soil moisture of 2014-2024 minus that of 1991-2013, per pixel and product. Descriptive: the cut in 2014 was chosen by looking at the data. | `figures/stl/03_long_series/mean_difference_2014-2024_minus_1991-2013.png` and its thesis version without title (`thesis_...`, Section 4.5) |
| `make_trend_animation_1991_2024.py` | Animated maps of the centred STL trend of the long series. | `figures/stl/03_long_series/centred_stl_trend_1991_2024.html` and `.gif` |

```
python python_scripts\05_stl\run_stl_exploracion.py
python python_scripts\05_stl\run_stl_completo.py
python python_scripts\05_stl\plot_stl_slopes.py
python python_scripts\05_stl\plot_stl_slopes_1991_2024.py
```

Both `run_stl_exploracion.py` and `run_stl_completo.py` use the windows of 1, 3, 5 and 7 years (`TREND_WINDOWS_YEARS`); the main window of the exploration is 5 years (`MAIN_WINDOW_YEARS`). `N_JOBS > 1` in `run_stl_completo.py` needs `joblib`.

Internal flow: `stl_cube` (or the loop over pixels of the exploration) → `stl_series` → `statsmodels STL(...).fit()`.
