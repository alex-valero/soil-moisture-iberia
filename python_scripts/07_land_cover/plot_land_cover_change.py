"""
How much does the land cover change in each 0.25 deg pixel? Net change between years, from the group
fractions computed by compute_fractions.py (definition in land_cover/change.py: share of the pixel
that changed group; a net change, so a lower bound of the real change).

Purpose: to check whether the land cover is stable enough over 2010-2022 that changes of land cover
cannot explain changes in the soil moisture trend.

    - CCI LC: net change of every year 2011-2022 with respect to 2010 (map of 2010 -> 2022 and the
      mean over the mask year by year). The product changes version between 2015 (v2_0_7cds) and
      2016 (v2_1_1); a step there in the yearly curve may be due to the version, not to real change.
    - CORINE: net change 2012 -> 2018, as an independent check (the 2012 map is the version revised
      in the 2018 campaign, so the difference is real change; changes of 5 ha or more only).
Each product with its own groups (CCI: 9 groups; CORINE: level 2). Means over the mask are simple
means of the pixels (all pixels have about the same area). No threshold of relevant change is set.

Input:  Data\\SM\\processed\\land_cover\\{cci_lc_fractions_2010_2022, corine_fractions_2012_2018}.nc
Output: figures\\land_cover\\04_change\\net_change_maps.png
        figures\\land_cover\\04_change\\net_change_series_cci_lc.png
It prints the median, 95th percentile and maximum of the net change per pixel, the mean net change
of each year (CCI LC) and the mean gain or loss of each group.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\07_land_cover\\plot_land_cover_change.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from land_cover import plots  # noqa: E402
from land_cover.change import group_change  # noqa: E402
from land_cover.fractions import CCI_FRACTIONS_FILE, CORINE_FRACTIONS_FILE  # noqa: E402

# ---------------- settings ----------------
CCI_REFERENCE_YEAR = 2010
CCI_LAST_YEAR = 2022
CCI_VERSION_CHANGE_AFTER = 2015   # v2_0_7cds up to 2015, v2_1_1 from 2016
CORINE_YEARS = (2012, 2018)
OUT_DIR = config.FIGURES_DIR / "land_cover" / "04_change"


def print_change_summary(label, net_change, group_difference, group_names):
    """Statistics of the net change per pixel and mean gain or loss of each group (in % of the pixel)."""
    values = 100 * net_change[~np.isnan(net_change)]
    print(f"\n{label} ({values.size} pixels)")
    print(f"  net change per pixel: median {np.median(values):.2f} %, 95th percentile "
          f"{np.percentile(values, 95):.2f} %, max {np.max(values):.2f} %")
    print("  mean over the pixels of the change of each group (positive: gains area) and mean |change|:")
    for g in range(len(group_names)):
        difference = 100 * group_difference[g]
        print(f"    {group_names[g]:52s} {np.nanmean(difference):+7.3f} %   |{np.nanmean(np.abs(difference)):6.3f} %|")


def read_group_fractions(path):
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    group_names = []
    for name in ds["group"].values:
        group_names.append(str(name))
    return ds, group_names


net_change_maps = {}

# ---------------- 1. CCI LC: every year with respect to the reference year ----------------
cci, cci_group_names = read_group_fractions(CCI_FRACTIONS_FILE)
reference = cci["group_fraction"].sel(year=CCI_REFERENCE_YEAR).values
lat = cci["lat"].values
lon = cci["lon"].values

years = []
mean_change = []
print(f"CCI LC: mean over the mask of the net change with respect to {CCI_REFERENCE_YEAR}")
for year in range(CCI_REFERENCE_YEAR + 1, CCI_LAST_YEAR + 1):
    net_change, group_difference = group_change(reference, cci["group_fraction"].sel(year=year).values)
    years.append(year)
    mean_change.append(float(np.nanmean(net_change)))
    print(f"  {year}: {100 * mean_change[-1]:.2f} %")
    if year == CCI_LAST_YEAR:
        label = f"CCI LC {CCI_REFERENCE_YEAR} → {CCI_LAST_YEAR} (9 groups)"
        net_change_maps[label] = net_change
        print_change_summary(label, net_change, group_difference, cci_group_names)

# ---------------- 2. CORINE: 2012 -> 2018 ----------------
corine, corine_group_names = read_group_fractions(CORINE_FRACTIONS_FILE)
if not (np.allclose(corine["lat"].values, lat) and np.allclose(corine["lon"].values, lon)):
    raise ValueError("the CCI LC and CORINE grids do not match")
net_change, group_difference = group_change(corine["group_fraction"].sel(year=CORINE_YEARS[0]).values,
                                            corine["group_fraction"].sel(year=CORINE_YEARS[1]).values)
label = f"CORINE {CORINE_YEARS[0]} → {CORINE_YEARS[1]} (level 2)"
net_change_maps[label] = net_change
print_change_summary(label, net_change, group_difference, corine_group_names)

# ---------------- 3. Figures ----------------
saved = []
title = "Net land cover change of each 0.25° pixel (share of the pixel that changed group)"
saved.append(plots.plot_net_change_maps(net_change_maps, lat, lon, title, str(OUT_DIR / "net_change_maps.png")))
title = (f"CCI LC: mean over the 1000 mask pixels of the net change with respect to {CCI_REFERENCE_YEAR} "
         f"(9 groups)")
saved.append(plots.plot_net_change_series(years, mean_change, CCI_REFERENCE_YEAR, CCI_VERSION_CHANGE_AFTER, title,
                                          str(OUT_DIR / "net_change_series_cci_lc.png")))

print("\nFigures saved:")
for path in saved:
    print("  ", path)
