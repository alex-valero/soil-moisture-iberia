# clustering: grouping pixels by the behaviour of their STL trend

Functions used by the scripts in [`../06_clustering/`](../06_clustering/). Import the modules directly, e.g. `from clustering.shape import pixel_curves`.

| Module | Content |
|---|---|
| `shape.py` | `pixel_curves` (STL trend cube → one curve per valid pixel), `values_to_map` (back to a lat/lon map), `correlation_distance` (1 − r between curves: only the shape is compared), `k_distance` (sorted distance to the k-th neighbour, to choose `eps`), `remove_common_signal` (`none`, `subtract` the Iberia mean curve, or `regress` it out and return β). |
| `dbscan.py` | `dbscan_labels` (DBSCAN of scikit-learn on a precomputed distance matrix) and `relabel_by_size` (groups numbered by size, 1 = largest; noise = 0). |
| `hierarchical.py` | `centred_curves` (level removed, amplitude kept), `ward_linkage` (Euclidean distance + Ward linkage, scipy) and `cut_tree` (cut into a fixed number of groups). |
| `plots.py` | Figures: k-distance graphs, cluster and slope maps, β maps, dendrograms and the per-group curve summary. |
