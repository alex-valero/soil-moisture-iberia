# stl_tools: STL decomposition package

A wrapper around `statsmodels.tsa.seasonal.STL` (Cleveland et al. 1990) that does not reimplement the algorithm. It adds "periodic" seasonality (the same annual cycle every year, as `s.window = "periodic"` in R), the conversion from years to windows in months, and the application to a `(time, lat, lon)` cube.

| Module | Content |
|---|---|
| `data.py` | Loads monthly ERA5-Land and CCI with the same mask as ROCK PCA (`iberia_mask.nc`, 1000 pixels). |
| `decompose.py` | `trend_window_from_years` (years → odd number of months), `stl_series` (one series) and `stl_cube` (every pixel of a cube). |
| `diagnostics.py` | Objective checks: variance per component, residual autocorrelation, seasonal leak. |
| `pixels.py` | Pixel selection by criteria declared a priori (each pixel is a small dict with name, indices and coordinates). |
| `plots.py` | Figures of the decomposition, of the trend against the CCI `gapmask` and of the slope maps. |
| `results.py` | Check (trend + seasonal + residual = series), NetCDF attributes, saving and loading of the STL results (used by `05_stl/run_stl_completo.py`). |
| `slopes.py` | Per-pixel slope per decade of a monthly cube, Theil-Sen or least squares (used by `05_stl/plot_stl_slopes.py`). |

With `robust=False`, STL is linear: standardizing each pixel before or after decomposing makes no difference. A test checks this, in `../tests/test_stl_tools.py`.
