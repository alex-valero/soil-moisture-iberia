# land_cover: reading and plotting of the land cover maps

Functions used by the scripts in [`../07_land_cover/`](../07_land_cover/). Import the modules directly, e.g. `from land_cover.data import read_cci_map`.

| Module | Content |
|---|---|
| `data.py` | `read_cci_map` (CCI LC classes, lat, lon and legend from the NetCDF attributes), `read_corine_map` and `read_corine_legend` (CORINE GeoTIFF and the legend of its documentation ZIP). `cci_areas_by_pixel` and `corine_areas_by_pixel`: area of each class inside each pixel of the 1000-pixel Iberia mask (sea and no data excluded and reported apart, CCI weighted by cell area; CORINE processed in blocks of rows), the base of everything else. `cci_percentages_in_mask`, `corine_percentages_in_mask`, `mask_percentages`, `percentage_table`: class percentages of the whole mask. Helpers `read_iberia_mask`, `mask_pixel_of_points`, `corine_sea_at_points`. |
| `fractions.py` | The groups (`CORINE_GROUPS`, `CCI_GROUPS`), `pixel_fractions` (areas → class fractions of each pixel), `group_fractions` (sum of the classes of each group; error if a present class is in no group or a class is in two), `dominant_group`, `fractions_dataset`, `verify_fractions` and `save_fractions` (NetCDF, zlib 4), and the output paths. |
| `curves.py` | `group_trend_curves`: for each group, the pixels where it occupies at least a minimum fraction, their STL trend curves centred (each pixel minus its mean), the median and the 25-75 % band. |
| `change.py` | `group_change`: net land cover change of each pixel between two years (½ · Σ \|Δ group fraction\|, the share of the pixel that changed group; a lower bound, since opposite changes inside a pixel cancel) and the change of each group. |
| `plots.py` | `plot_class_map` (class map at native resolution in the projection of the data, official colours, legend of the classes present, outline of the Iberia mask), `colour_image`, `corine_projection` (EPSG:3035 for cartopy). On the 0.25° grid: `plot_group_fraction_maps`, `plot_dominant_group`, `plot_dominant_fraction_histograms`, `plot_group_trend_curves`, `plot_net_change_maps`, `plot_net_change_series`, with one fixed colour per group (`GROUP_COLOURS`). |

Tests with synthetic data: `python_scripts/tests/test_land_cover.py`.
