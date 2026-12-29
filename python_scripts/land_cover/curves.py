"""
STL trend curves of the pixels where a land cover group occupies at least a minimum fraction.

For each group, the pixels whose fraction of that group is >= minimum_fraction are selected, and their
STL trend curves, centred (each pixel minus its own time mean), are summarised by the median and the
25-75 % band over the pixels, at each month. Centred, to compare the shape of the change and not the
level, which depends mostly on the climate of each region (the curves as they are were dropped on
29-oct-2026: the level hides the shape).

Descriptive only: no test is made, and the selected pixels of a group are usually concentrated in a
few regions, so a group curve mixes the effect of the land cover with that of the regional climate.
"""
import numpy as np


def group_trend_curves(trend, group_fraction, group_names, minimum_fraction, minimum_pixels):
    """
    trend: (n_time, n_lat, n_lon) STL trend (NaN outside the mask);
    group_fraction: (n_groups, n_lat, n_lon) in 0-1 (NaN outside the mask).
    Returns a list with one dict per group:
        name, n_pixels, plotted (n_pixels >= minimum_pixels), selected (n_lat, n_lon) bool map,
        curves (n_pixels, n_time) centred, median, p25, p75 (n_time,; NaN if no pixel).
    """
    n_time = trend.shape[0]
    results = []
    for g in range(len(group_names)):
        fraction = group_fraction[g]
        has_trend = ~np.isnan(trend).any(axis=0)
        selected = (np.nan_to_num(fraction, nan=0.0) >= minimum_fraction) & has_trend

        curves = trend[:, selected].T      # (n_pixels, n_time)
        curves = curves - curves.mean(axis=1, keepdims=True)   # centred: each pixel minus its mean

        n_pixels = curves.shape[0]
        if n_pixels > 0:
            median = np.median(curves, axis=0)
            p25 = np.percentile(curves, 25, axis=0)
            p75 = np.percentile(curves, 75, axis=0)
        else:
            median = np.full(n_time, np.nan)
            p25 = np.full(n_time, np.nan)
            p75 = np.full(n_time, np.nan)

        results.append({
            "name": group_names[g],
            "n_pixels": n_pixels,
            "plotted": n_pixels >= minimum_pixels,
            "selected": selected,
            "curves": curves,
            "median": median,
            "p25": p25,
            "p75": p75,
        })
    return results
