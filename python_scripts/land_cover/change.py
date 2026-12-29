"""
Land cover change between two years in each 0.25 deg pixel, from the group fractions of fractions.py.

Net change of a pixel = 1/2 * sum over the groups of |fraction after - fraction before|: the share of
the pixel that went from one group to another. The 1/2 is there because every change is counted
twice in the sum (once where a group loses area and once where another group gains it); e.g. if 8 %
of the pixel goes from rainfed cropland to shrubland, the net change is 0.08.

It is a NET change, a lower bound of the real (gross) change: changes in opposite directions inside
the same pixel cancel (5 % rainfed -> shrub in one place and 5 % shrub -> rainfed in another gives 0).
The gross change would need a cell-by-cell comparison of the native maps.
Changes between classes of the same group are not counted.
"""
import numpy as np


def group_change(group_fraction_before, group_fraction_after):
    """
    group_fraction_before, group_fraction_after: (n_groups, n_lat, n_lon) in 0-1, NaN where the pixel
    has no data (same groups, in the same order).
    Returns (net_change (n_lat, n_lon), group_difference (n_groups, n_lat, n_lon)):
        net_change in 0-1, as defined above; group_difference = after - before (positive: the group
        gains area). Both NaN where the pixel has no data in either year.
    """
    group_difference = group_fraction_after - group_fraction_before
    net_change = 0.5 * np.sum(np.abs(group_difference), axis=0)

    no_data = np.isnan(group_fraction_before[0]) | np.isnan(group_fraction_after[0])
    net_change[no_data] = np.nan
    group_difference[:, no_data] = np.nan
    return net_change, group_difference
