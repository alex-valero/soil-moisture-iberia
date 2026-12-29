"""
Splitting pixels by a soil texture fraction (clay, sand or silt) for hypothesis H4.
"""
import numpy as np


def tercile_labels(values, groups):
    """
    Split the pixels into terciles of `values` (e.g. % clay), separately inside each group (e.g. each
    Ward cluster), so that every group has three parts of about the same size.

    values: (n_pixels,) fraction of each pixel.
    groups: (n_pixels,) group of each pixel (0 .. k-1).
    Returns:
        labels: (n_pixels,) 0 = lowest third, 1 = middle third, 2 = highest third
        edges: {group: (lower edge of the middle third, lower edge of the highest third)}
    A pixel equal to an edge goes to the lower third.
    """
    labels = np.zeros(len(values), dtype="int64")
    edges = {}
    for group in np.unique(groups):
        in_group = groups == group
        first_edge, second_edge = np.quantile(values[in_group], [1.0 / 3.0, 2.0 / 3.0])
        group_labels = np.zeros(int(in_group.sum()), dtype="int64")
        group_values = values[in_group]
        group_labels[group_values > first_edge] = 1
        group_labels[group_values > second_edge] = 2
        labels[in_group] = group_labels
        edges[int(group)] = (float(first_edge), float(second_edge))
    return labels, edges
