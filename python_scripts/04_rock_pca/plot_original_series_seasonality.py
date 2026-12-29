"""
How much of ROCK-PCA on the ORIGINAL monthly series (with the seasonal cycle) is seasonal.

Reads the saved results of ROCK-PCA on the original monthly soil moisture of ERA5-Land and CCI
(rock_pca_results\\{era5,cci}_monthly_rockpca.nc; nothing is recomputed) and draws one figure:
  (a), (b) explained variance of every component of each product, with the bars coloured by the type of
           its dominant period (annual, semiannual, 3-/4-month, interannual, other), as in the titles
           of the overview figures (rock_pca.pipeline: dominant_period_months and _period_label);
  (c)      real part of the time series of component 0 of both products.
Why: to show in the thesis that, when the seasonal cycle is kept, ROCK-PCA spends most of the variance
on the annual cycle and its harmonics, so a slow trend has no room to appear as a component.

Output: figures\\rock_pca\\01_mensual_original\\original_series_variance_by_period.png
It also prints, for every component, its % of variance, its dominant period and its type.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\04_rock_pca\\plot_original_series_seasonality.py
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Patch

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca.pipeline import _period_label, dominant_period_months  # noqa: E402

# ---------------- settings ----------------
RESULTS_DIR = config.ROCKPCA_RESULTS_DIR
PRODUCTS = {"ERA5-Land": "era5_monthly_rockpca.nc", "CCI": "cci_monthly_rockpca.nc"}
FIG_PATH = config.FIGURES_DIR / "rock_pca" / "01_mensual_original" / "original_series_variance_by_period.png"
RECORD_MONTHS = 180            # 2010-2024, monthly
# Type of the dominant period -> (legend text, colour). 3- and 4-month periods are drawn together:
# both are harmonics of the annual cycle.
PERIOD_TYPES = {"annual": ("Annual (~12 months)", "#257de0"),
                "semiannual": ("Semiannual (~6 months)", "#f47230"),
                "harmonic": ("3 or 4 months", "#00b894"),
                "interannual": ("Interannual (> 18 months)", "#f2a600"),
                "trend-like": ("Trend-like (≥ half the record)", "#ee7fac"),
                "other": ("Other", "#9c9c9c")}
PRODUCT_COLOURS = {"ERA5-Land": "#257de0", "CCI": "#f47230"}   # panel c

# ---------------- 1. read the results and classify every component ----------------
results = {}
for product, file_name in PRODUCTS.items():
    ds = xr.open_dataset(RESULTS_DIR / file_name)
    time_dim = "day" if "day" in ds.dims else "time"
    variance = ds["explained_variance_pct"].values
    types = []
    print(f"\n{product}: {ds.sizes['component']} components")
    for k in range(ds.sizes["component"]):
        period = dominant_period_months(ds["pc_real"].values[k], ds["pc_imag"].values[k], 1.0)
        label = _period_label(period, RECORD_MONTHS)
        if label in ("3-month", "4-month"):
            period_type = "harmonic"
        else:
            period_type = label
        types.append(period_type)
        print(f"  C{k}: {variance[k]:5.1f} %  period {period:6.1f} months  ({label})")
    results[product] = {"variance": variance, "types": types,
                        "time": ds[time_dim].values, "pc0": ds["pc_real"].values[0]}
    ds.close()

    # share of the variance of the annual cycle and its harmonics
    seasonal = 0.0
    for k in range(len(variance)):
        if types[k] in ("annual", "semiannual", "harmonic"):
            seasonal = seasonal + variance[k]
    results[product]["seasonal"] = seasonal
    print(f"  annual + semiannual + 3/4-month: {seasonal:.1f} % of the variance of the retained components")

# ---------------- 2. figure ----------------
fig = plt.figure(figsize=(11, 7), layout="constrained")
grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.9])
ax_bars = [fig.add_subplot(grid[0, 0])]
ax_bars.append(fig.add_subplot(grid[0, 1], sharey=ax_bars[0]))
ax_time = fig.add_subplot(grid[1, :])

types_present = []
for i, product in enumerate(PRODUCTS):
    ax = ax_bars[i]
    variance = results[product]["variance"]
    colours = []
    for period_type in results[product]["types"]:
        colours.append(PERIOD_TYPES[period_type][1])
        if period_type not in types_present:
            types_present.append(period_type)
    ax.bar(np.arange(len(variance)), variance, color=colours, width=0.8, edgecolor="white", linewidth=1)
    ax.set_xticks(np.arange(len(variance)))
    ax.set_xticklabels([f"C{k}" for k in range(len(variance))], fontsize=8)
    ax.set_title(f"({'ab'[i]}) {product}: {len(variance)} components; annual cycle and harmonics "
                 f"{results[product]['seasonal']:.0f} %", fontsize=10, loc="left")
    ax.set_xlabel("Component")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
ax_bars[0].set_ylabel("Explained variance (%)")
plt.setp(ax_bars[1].get_yticklabels(), visible=False)

# one legend for both bar panels, in the order of PERIOD_TYPES
handles = []
for period_type, (text, colour) in PERIOD_TYPES.items():
    if period_type in types_present:
        handles.append(Patch(facecolor=colour, label=text))
ax_bars[1].legend(handles=handles, fontsize=8, title="Dominant period", title_fontsize=8, loc="upper right")

for product in PRODUCTS:
    ax_time.plot(results[product]["time"], results[product]["pc0"], color=PRODUCT_COLOURS[product],
                 linewidth=1.5, label=f"{product} C0 ({results[product]['variance'][0]:.1f} %)")
ax_time.axhline(0, color="0.6", linewidth=0.8)
ax_time.set_title("(c) Time series of component 0, real part", fontsize=10, loc="left")
ax_time.set_ylabel("Re(PC) (dimensionless)")
ax_time.legend(fontsize=8, loc="upper right", ncol=2)
ax_time.grid(alpha=0.3)

# No figure title (the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it)
os.makedirs(FIG_PATH.parent, exist_ok=True)
fig.savefig(FIG_PATH, dpi=200)
plt.close(fig)
print("\nfigure saved:", FIG_PATH)
