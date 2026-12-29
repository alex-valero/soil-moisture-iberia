"""
ROCK-PCA on the monthly anomalies (output of 03_masks_aggregation/make_anomalies.py).

Run AFTER make_anomalies.py. It saves to rock_pca_results\\{era5,cci}_monthly_{anom,zanom}_rockpca.nc
and the figures to figures\\rock_pca\\02_mensual_zanom or 03_mensual_anom.

Configuration = that of the TFM monthly runs: n_rot=20, n_pow=1 (p=1, Varimax), n_sig=100, kernel and
kurtosis as in the paper, exclusion of degenerate sigmas (threshold 0.5), Iberia mask (n=1000).

For each run it also prints the SIGMA CHECK: how much of the kernel is on its diagonal for the chosen
sigma and for the first sigmas of the grid. Reason: the sigma grid depends on the scale of the data;
with anomalies in m3/m3 the values are small and the kernel can get close to degeneracy (dominant
diagonal) without reaching the 0.5 exclusion threshold.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\04_rock_pca\\run_rockpca_anomalias.py
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows: plt.show() inside RockPCARun does nothing
import matplotlib.pyplot as plt
import numpy as np

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca import RockPCARun  # noqa: E402

# ---------------- settings ----------------
# For each product: variable in the anomaly file, name of its time dimension and label
PRODUCTS = {"era5": ("swvl1_daily_mean", "day", "ERA5-Land"), "cci": ("sm", "time", "CCI")}
ANOMALY_TYPES = {"anom": "anomaly (m3/m3)", "zanom": "standardized anomaly"}
FIGURE_SUBFOLDER = {"zanom": "02_mensual_zanom", "anom": "03_mensual_anom"}
MAKE_PLOTS = True
N_ROT, N_POW, N_SIG = 20, 1, 100
DIAGONAL_WARNING = 0.2

# ---------------- steps ----------------
os.makedirs(config.ROCKPCA_RESULTS_DIR, exist_ok=True)
for product, (variable, time_dim, label) in PRODUCTS.items():
    for anomaly_type, description in ANOMALY_TYPES.items():
        name = f"{label} monthly {anomaly_type}"
        run = RockPCARun(name=name, nc_path=str(config.ANOM_DIR / f"{product}_monthly_{anomaly_type}.nc"),
                         var_name=variable, time_dim=time_dim,
                         fig_dir=str(config.FIGURES_DIR / "rock_pca" / FIGURE_SUBFOLDER[anomaly_type]),
                         mask_path=str(config.IBERIA_MASK), n_rot=N_ROT, n_pow=N_POW, n_sig=N_SIG)
        run.fit()
        print(f"\n=== {name} ({description}) ===")
        print(run.component_summary().to_string())

        # Sigma check: share of the kernel on its diagonal for the chosen sigma
        attrs = run.result_ds.attrs
        chosen = int(np.argmin(np.abs(run._sigmas - attrs["optimal_sigma"])))
        diagonal_share = float(run._diag_share[chosen])
        first_four = np.round(run._diag_share[:4], 3).tolist()
        print(f"[sigma check] chosen idx={chosen}, c={attrs['optimal_rot']}; diagonal share of the chosen "
              f"sigma = {diagonal_share:.3f}; first 4 sigmas: {first_four}; excluded: {attrs['n_sigma_excluded']}")
        if diagonal_share > DIAGONAL_WARNING:
            print("   WARNING: the chosen sigma has a dominant diagonal (>0.2): the kernel is close to "
                  "degeneracy; a single month weighs a lot. Distrust this run (c and kurtosis).")

        run.save(str(config.ROCKPCA_RESULTS_DIR / f"{product}_monthly_{anomaly_type}_rockpca.nc"))
        if MAKE_PLOTS:
            run.plot_overview(n=6)
            run.plot_kurtosis_diagnostics()
            plt.close("all")
