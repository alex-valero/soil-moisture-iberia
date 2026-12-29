"""
clustering: grouping of pixels by the behaviour of their STL trend.

Modules (import them directly, e.g. `from clustering.shape import pixel_curves`):
  shape         pixel curves, correlation distance (1 - r), k-distance curves, common signal and beta
  dbscan        DBSCAN on a precomputed distance matrix
  hierarchical  Ward hierarchical clustering of the centred curves
  plots         figures
The scripts that use them are in python_scripts/06_clustering/.
"""
