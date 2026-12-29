"""
Figure of the leading ROCK-PCA components of the standardized monthly anomalies (zanom) of ERA5-Land and CCI,
side by side, for the thesis.

Reads the saved results (rock_pca_results\\{era5,cci}_monthly_zanom_rockpca.nc; nothing is recomputed) and
draws one row per component (C0, C1, C2): real part of the spatial pattern of each product and the real part
of both time series overlaid, with the correlations between the products in the title.

Output: figures\\rock_pca\\02_mensual_zanom\\zanom_common_modes_era5_cci.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\04_rock_pca\\plot_zanom_common_modes.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca.component_parts import load_zanom_and_rockpca  # noqa: E402
from rock_pca.plots_thesis import plot_common_modes  # noqa: E402

# ---------------- settings ----------------
COMPONENTS = [0, 1, 2]        # the three components that are alike in both products
FIG_PATH = config.FIGURES_DIR / "rock_pca" / "02_mensual_zanom" / "zanom_common_modes_era5_cci.png"
TITLE = "ROCK PCA of the standardised monthly anomalies, 2010–2024: components common to ERA5-Land and CCI"

# ---------------- 1. read the results ----------------
_, valid_era5, _, _, result_era5 = load_zanom_and_rockpca("era5")
_, valid_cci, _, _, result_cci = load_zanom_and_rockpca("cci")
assert np.array_equal(valid_era5, valid_cci), "ERA5-Land and CCI must have the same valid pixels"
print("valid pixels:", int(valid_era5.sum()))

# ---------------- 2. check that every pair of components correlates positively ----------------
# (the sign of a component is arbitrary; the figure does not flip it, so the pairs must already agree)
for k in COMPONENTS:
    r = np.corrcoef(result_era5["spatial_pattern"].values[k][valid_era5],
                    result_cci["spatial_pattern"].values[k][valid_cci])[0, 1]
    assert r > 0, f"C{k}: the maps of ERA5-Land and CCI correlate negatively ({r:.2f}); flip one of them"

# ---------------- 3. figure ----------------
plot_common_modes(result_era5, result_cci, valid_era5, COMPONENTS, TITLE, FIG_PATH, show_title=False)   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
