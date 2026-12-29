"""
Comparison of two maps (lat, lon) of the same grid, e.g. the slope of the STL trend of a climate
variable and that of soil moisture.
"""
import numpy as np
from scipy.stats import rankdata


def spatial_correlation(map_a, map_b, pixels):
    """
    Pearson and Spearman correlation between two 2D maps over the pixels where `pixels` (2D boolean)
    is True. Spearman = Pearson of the ranks (less sensitive to a few extreme pixels).
    Returns (pearson, spearman, number of pixels). Stops if a selected pixel is NaN in either map.
    """
    values_a = np.asarray(map_a)[pixels]
    values_b = np.asarray(map_b)[pixels]
    if not (np.isfinite(values_a).all() and np.isfinite(values_b).all()):
        raise ValueError("a selected pixel has no value in one of the maps")
    pearson = np.corrcoef(values_a, values_b)[0, 1]
    spearman = np.corrcoef(rankdata(values_a), rankdata(values_b))[0, 1]
    return float(pearson), float(spearman), int(len(values_a))
