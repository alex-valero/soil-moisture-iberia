# 06_clustering: grouping pixels by the behaviour of their STL trend

The logic is in the [`../clustering/`](../clustering/) package. Each script is a short recipe: the settings are constants at the top (products, windows, `EPS`, `MIN_SAMPLES`, `N_CLUSTERS`…) and the steps follow in order. To change a setting, edit the constant; there are no command-line options.

Input of every script: the STL trend of the 1000 pixels of the Iberia mask (`stl_results/{era5,cci}_monthly_stl_{1,3,5,7}y.nc`), ERA5-Land and CCI separately, without lat/lon. Run after `05_stl/run_stl_completo.py`. Only figures are saved; the group labels are not.

| Script | What it does | Output (`figures/clustering/`) |
|---|---|---|
| `plot_k_distance.py` | DBSCAN step 1: k-distance graphs (k = 5, 10, 20) to choose `eps`. Distance 1 − r (only the shape of the curves is compared), optionally after removing the signal common to all pixels (`subtract` or `regress`). | `01_k_distance/` |
| `plot_k_distance_euclidean.py` | The same k-distance graphs with the Euclidean distance between centred curves. | `01_k_distance/k_distance_euclidean_k{5,10,20}.png` |
| `run_dbscan.py` | DBSCAN step 2: DBSCAN with `EPS = 0.1` and `MIN_SAMPLES = 10, 20`. Next to each cluster map, the Theil-Sen slope of the same trend. Prints the number of clusters, their sizes and the noise. | `02_dbscan/` |
| `plot_dbscan_cells.py` | DBSCAN with the parameter pairs that gave at least 2 large clusters (5-year window): cluster maps, mean curves and Jaccard overlap between products. | `02_dbscan/cells/` |
| `plot_common_signal.py` | Maps of β: how strongly each pixel's trend follows the mean curve of all pixels (least-squares fit). Prints the check that the remainder is uncorrelated with the mean curve. | `03_common_signal/beta_maps.png` |
| `plot_dendrograms.py` | Hierarchical step 1: Ward dendrograms (curves centred in time, Euclidean distance), last 30 merges, to decide where to cut. | `04_hierarchical/dendrograms_ward.png` |
| `plot_ward_clusters.py` | Hierarchical step 2: cuts the Ward tree into `N_CLUSTERS = 3` groups. Per window, cluster and slope maps plus the centred curves of each group. Prints the size of each group. | `04_hierarchical/ward_<k>clusters_<N>y_centred.png` |
| `plot_gap_statistic.py` | Number of Ward groups from the gap statistic (Tibshirani et al. 2001), for the four windows; k = 1 (no groups) is a possible answer. | `04_hierarchical/gap_statistic_<N>y.png` |
| `compare_ward_products.py` | Pairs the Ward groups of ERA5-Land and CCI one to one by the shape of their mean curves (1 − r) and gives their Jaccard overlap. | printed to screen |
| `plot_thesis_figures.py` | The four figures of the thesis (Results, clustering section), with the same settings as the scripts above. Since 16-dec-2026 the thesis uses one clustering: Ward on the 1-year trend (2010-2024), k = 3. Figures: Ward groups, 1-year window (cluster maps and centred curves, no slope maps); Ward dendrogram, 1-year window, with the cut into 3 groups; gap statistic (only Gap(k) ± s_k) of the 5- and 1-year windows; DBSCAN, 1-year window (maps with ε = 0.1, MinPts = 10, plus the number of clusters with ≥ 50 pixels over the sweep of `run_dbscan_sweep.py`). With the 1-year window the groups correspond one to one between products and have the same colour. Prints group sizes, merge heights, extremes of the group mean curves, gap values, DBSCAN sizes and the correlation between the group mean curves of the two products (pairing check). | `04_hierarchical/thesis_ward_3clusters_1y.png`, `04_hierarchical/thesis_dendrogram_1y.png`, `04_hierarchical/thesis_gap_statistic_5y_1y.png`, `02_dbscan/thesis_dbscan_1y.png` |

```
python python_scripts\06_clustering\plot_k_distance.py
python python_scripts\06_clustering\run_dbscan.py
python python_scripts\06_clustering\plot_common_signal.py
python python_scripts\06_clustering\plot_dendrograms.py
python python_scripts\06_clustering\plot_ward_clusters.py
python python_scripts\06_clustering\plot_thesis_figures.py
```

Groups are numbered by size (1 = largest). DBSCAN needs `scikit-learn`; Ward uses `scipy`.
