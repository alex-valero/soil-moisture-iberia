# 09_soil

Soil properties used to test hypothesis H4: after very dry periods, does soil moisture recover worse on some soil types (surface crust, water repellency, cracking clays)?

| Script | What it does | Output |
|---|---|---|
| `download_soilgrids.py` (needs internet) | Downloads the SoilGrids 2.0 clay, sand and silt fractions of the 0-5 cm layer (mean prediction), cut to Iberia, in the native 250 m Homolosine grid, without resampling | `Data/soil/soilgrids/soilgrids_<variable>_0-5cm_mean_iberia.tif` (and the downloaded tiles in `Data/soil/soilgrids/tiles/`) |
| `plot_trend_by_texture.py` | Exploratory: inside each Ward cluster (5 years) of ERA5-Land and of CCI, pixels split into clay, sand and silt terciles; mean centred STL trend of soil moisture and of E-OBS precipitation per tercile | `figures/soil/trend_by_texture/` (6 figures) |
| `plot_thesis_figure.py` | Figure of the thesis (Section 4.4): the curves of `plot_trend_by_texture.py` for silt and CCI, plus two candidate figures with silt, clay and sand of CCI (soil moisture and precipitation, or soil moisture only), with the Ward groups of the 1-year trend (as in the clustering section) and the group colours of the clustering figures of the thesis (`THESIS_WARD_COLORS`) | `figures/soil/trend_by_texture/thesis_trend_by_silt_tercile_cci_ward1y_5y.png`, `thesis_trend_by_texture_tercile_cci_ward1y_5y_with_rain.png`, `thesis_trend_by_texture_tercile_cci_ward1y_5y.png` |
| `run_rain_response.py` | H4 method (16-nov-2026): per pixel, monthly anomalies; soil moisture = a + b · rain of 3 months; residual; D = rain of the 12 months before; residual = c0 + c · D (with and without the linear trend removed). CCI with E-OBS, ERA5-Land with its own rain (mm/day); March 2011 to December 2024 | `Data/SM/processed/soil/rain_response_<product>_2011-2024.nc` |
| `plot_rain_response.py` | Per product (CCI main, ERA5-Land as control): maps of c and c / b (b = response to recent rain, so c / b is comparable between pixels and products), with and without the trend removed; c / b against clay, sand and silt by region, with Spearman correlations (CCI with and without the pixels without observations) | `figures/soil/rain_response/<product>_*.png` (6 figures) |
| `run_rain_response_asymmetry.py` | Same method with a separate slope for dry and wet previous 12 months (bend at D = 0), with and without a linear time term in the fit; at least 12 months are required on each side | `Data/SM/processed/soil/rain_response_asymmetry_<product>_2011-2024.nc` |
| `plot_rain_response_asymmetry.py` | Maps of the dry and wet slopes and their relation with clay, sand and silt | `figures/soil/rain_response/<product>_asymmetry_*.png` |
| `aggregate_soilgrids.py` | Mean fraction (%) and its standard deviation per 0.25° pixel: each 250 m cell goes to the pixel where its centre falls; simple mean (the projection keeps areas); cells without data left out | `Data/SM/processed/soil/soilgrids_texture_0-5cm_025deg.nc` |

## SoilGrids 2.0

Poggio et al. (2021), SOIL 7, 217-240, [10.5194/soil-7-217-2021](https://doi.org/10.5194/soil-7-217-2021). No account is needed.

- Int16 values in **g/kg** (divide by 10 for %), no data = -32768. Checked on the downloaded data: clay + sand + silt = 999-1001 in every land cell.
- Window: the edges of the 0.25° analysis grid (35.75-44.0 N, 9.5 W-4.5 E) plus 0.1°, turned into the native projection: 6042 x 3748 cells, 102 tiles per variable.

## How the download works, and why

Each layer is published on the ISRIC WebDAV server (`files.isric.org`) as a virtual raster (VRT) made of tiles of 450 x 450 cells (sea-only tiles do not exist). The server often refuses new connections. When the VRT is read directly over the internet, GDAL prints an error for each tile that fails but **fills it with no data and carries on**, so the result looks complete but has holes (it happened on the first try, 13-nov-2026). The same would happen when exporting the layer from QGIS.

So the logic in [`soil/soilgrids.py`](../soil/soilgrids.py):

1. downloads the VRT (the list of tiles);
2. selects the tiles that overlap the Iberia window;
3. downloads each tile with one reused connection (`requests.Session`), retrying when it fails, and checks that it can be read;
4. only if every tile is there, reads the window from the local VRT and saves one GeoTIFF per variable.

The script is resumable: tiles and layers already downloaded are skipped. At the end it checks that the three fractions have no data in the same cells and add up to about 1000 g/kg.
