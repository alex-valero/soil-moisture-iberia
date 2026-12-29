"""
Pixel curves and distances between them, for clustering pixels by the behaviour of their STL trend.

Each pixel is described by its curve (e.g. its STL trend: 180 monthly values), so the pixels of the
mask become a table `curves` with one row per pixel and one column per month.

Correlation distance: d = 1 - r, with r the Pearson correlation between the curves of two pixels.
The correlation removes each curve's mean (level) and divides by its standard deviation (amplitude),
so d only compares the SHAPE: d = 0 same shape, d = 1 unrelated, d = 2 opposite shape.

k-distance curve (to choose DBSCAN's eps): for each pixel, the distance to its (k-1)-th nearest OTHER
pixel, sorted from smallest to largest. In scikit-learn's DBSCAN, min_samples counts the point itself,
so a pixel is a core point for (eps, min_samples = k) exactly when this value is <= eps.
"""
import numpy as np

COMMON_SIGNAL_METHODS = ["none", "subtract", "regress"]


def pixel_curves(cube):
    """
    From a (time, lat, lon) cube, returns (curves, valid):
      curves : (number of valid pixels, number of months), one row per pixel
      valid  : (lat, lon) True/False map of the pixels used (those with a complete series)
    A pixel that is only partly NaN is an error.
    """
    values = cube.transpose("time", "lat", "lon").values.astype("float64")
    finite = np.isfinite(values)
    valid = finite.all(axis=0)
    if (finite.any(axis=0) & ~valid).any():
        raise ValueError("some pixels have partial gaps; complete series are needed")
    curves = values[:, valid].T
    return curves, valid


def values_to_map(values, valid):
    """Put one value per valid pixel (e.g. a cluster label or beta) back on the (lat, lon) grid, NaN elsewhere."""
    grid = np.full(valid.shape, np.nan)
    grid[valid] = values
    return grid


def correlation_distance(curves):
    """(n, n) matrix with 1 - r between every pair of rows of `curves`. Flat curves (no shape) are an error."""
    if np.any(curves.std(axis=1) == 0):
        raise ValueError("some curves are constant: their correlation (shape) is undefined")
    distance = 1.0 - np.corrcoef(curves)
    distance = np.clip(distance, 0.0, 2.0)   # remove tiny round-off errors outside [0, 2]
    np.fill_diagonal(distance, 0.0)
    return distance


def euclidean_distance(curves):
    """
    (n, n) matrix with the Euclidean distance between every pair of rows of `curves`
    (square root of the sum over the months of the squared differences), the distance used by Ward
    (clustering/hierarchical.py). Pass centred curves to compare shape and amplitude but not level.
    """
    from scipy.spatial.distance import cdist

    distance = cdist(curves, curves, metric="euclidean")
    np.fill_diagonal(distance, 0.0)
    return distance


def k_distance(distance, k):
    """
    Sorted distances of every pixel to its (k-1)-th nearest OTHER pixel (k = DBSCAN's min_samples).
    When a row of the distance matrix is sorted, position 0 is the pixel itself (distance 0), so
    position k-1 is its (k-1)-th nearest other pixel.
    """
    if k < 2 or k > distance.shape[0]:
        raise ValueError("k must be between 2 and the number of points")
    each_row_sorted = np.sort(distance, axis=1)
    return np.sort(each_row_sorted[:, k - 1])


def remove_common_signal(curves, method):
    """
    Remove the signal common to all pixels from the curves (n_pixels, n_months).
    The common signal m(t) is the plain mean of all pixels (all pixels weigh the same).

      "none"     : d_i = x_i                                     (beta_i = NaN, nothing removed)
      "subtract" : d_i = x_i - m                                 (beta_i = 1 for every pixel)
      "regress"  : x_i - mean(x_i) = beta_i * (m - mean(m)) + d_i, with beta_i by least squares:
                   beta_i = sum_t x_i'(t) m'(t) / sum_t m'(t)^2   (' = centred in time).
                   d_i is the part of x_i that is not correlated at all with m.
    Returns (d, m, beta): d (n_pixels, n_months), m (n_months,), beta (n_pixels,).
    """
    common = curves.mean(axis=0)
    if method == "none":
        return curves.copy(), common, np.full(curves.shape[0], np.nan)
    if method == "subtract":
        return curves - common, common, np.ones(curves.shape[0])
    if method == "regress":
        curves_centred = curves - curves.mean(axis=1, keepdims=True)
        common_centred = common - common.mean()
        beta = curves_centred @ common_centred / (common_centred @ common_centred)
        own_part = curves_centred - beta[:, None] * common_centred[None, :]
        return own_part, common, beta
    raise ValueError(f"unknown method {method!r}; use one of {COMMON_SIGNAL_METHODS}")
