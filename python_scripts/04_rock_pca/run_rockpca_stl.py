"""
ROCK-PCA on the STL components (trend and residual) of each trend window.

Run AFTER 05_stl/run_stl_completo.py (needs stl_results/{era5,cci}_monthly_stl_{N}y.nc).
Same ROCK-PCA configuration as the monthly anomaly runs (run_rockpca_anomalias.py): n_rot=20,
n_pow=1 (p=1, Varimax), n_sig=100, kernel and kurtosis of the paper, exclusion of degenerate sigmas
(threshold 0.5), Iberia mask (n=1000). The data are used as they come out of STL: rock() itself
removes the time mean of each pixel; no standardization is applied.

Outputs (nothing existing is overwritten):
    Data\\SM\\processed\\rock_pca_results\\stl\\{era5,cci}_stl_{N}y_{trend,resid}_rockpca.nc
    Data\\SM\\processed\\rock_pca_results\\stl\\summary.csv     one row per run
    figures\\rock_pca\\07_stl\\            overview (top 6) + kurtosis diagnostics

For each run it prints the component summary and the SIGMA CHECK: how much of the kernel is on its
diagonal for the chosen sigma (> 0.2 = close to degeneracy) and for the first sigmas of the grid.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\04_rock_pca\\run_rockpca_stl.py
"""
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows: plt.show() inside RockPCARun does nothing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca import RockPCARun  # noqa: E402
from stl_tools.data import PRODUCTS  # noqa: E402
from stl_tools.decompose import window_name  # noqa: E402
from stl_tools.results import stl_result_path  # noqa: E402

# ---------------- settings ----------------
PRODUCTS_TO_RUN = ["era5", "cci"]
TREND_WINDOWS_YEARS = [1, 3, 5, 7]
COMPONENTS = ["trend", "resid"]
MAKE_PLOTS = True
N_ROT, N_POW, N_SIG = 20, 1, 100      # ROCK-PCA search limits (as in the anomaly runs)
DIAGONAL_WARNING = 0.2                # same warning threshold as run_rockpca_anomalias.py
RESULTS_DIR = config.ROCKPCA_RESULTS_DIR / "stl"
FIG_DIR = config.FIGURES_DIR / "rock_pca" / "07_stl"

# ---------------- steps ----------------
os.makedirs(RESULTS_DIR, exist_ok=True)
summary_rows = []
for product in PRODUCTS_TO_RUN:
    for years in TREND_WINDOWS_YEARS:
        for component in COMPONENTS:
            name = f"{PRODUCTS[product]['label']} STL {window_name(years)} {component}"
            start_time = time.time()

            # 1. ROCK-PCA on this component of the STL decomposition
            run = RockPCARun(name=name, nc_path=stl_result_path(product, years), var_name=component,
                             time_dim="time", fig_dir=str(FIG_DIR), mask_path=str(config.IBERIA_MASK),
                             n_rot=N_ROT, n_pow=N_POW, n_sig=N_SIG)
            run.fit()
            summary = run.component_summary()
            print(f"\n=== {name} ===")
            print(summary.to_string())

            # 2. Sigma check: share of the kernel on its diagonal for the chosen sigma
            attrs = run.result_ds.attrs
            chosen = int(np.argmin(np.abs(run._sigmas - attrs["optimal_sigma"])))   # position in the grid
            diagonal_share = float(run._diag_share[chosen])
            first_four = np.round(run._diag_share[:4], 3).tolist()
            print(f"[sigma check] chosen idx={chosen}, c={attrs['optimal_rot']}; diagonal share of the chosen "
                  f"sigma = {diagonal_share:.3f}; first 4 sigmas: {first_four}; excluded: {attrs['n_sigma_excluded']}")
            if diagonal_share > DIAGONAL_WARNING:
                print(f"   WARNING: the chosen sigma has a dominant diagonal (>{DIAGONAL_WARNING}): the kernel is "
                      "close to degeneracy; a single month weighs a lot. Distrust this run (c and kurtosis).")

            # 3. Save the results and the figures
            run.save(str(RESULTS_DIR / f"{product}_stl_{years:g}y_{component}_rockpca.nc"))
            if MAKE_PLOTS:
                run.plot_overview(n=6)
                run.plot_kurtosis_diagnostics()
                plt.close("all")
            elapsed = time.time() - start_time
            print(f"[{name}] time: {elapsed:.0f} s")

            # 4. One row of the summary table
            top3 = summary.head(3)
            summary_rows.append({
                "product": product,
                "window": window_name(years),
                "component": component,
                "n_valid_pixels": attrs["n_valid_pixels"],
                "c": attrs["optimal_rot"],
                "p": attrs["optimal_pow"],
                "sigma": attrs["optimal_sigma"],
                "sigma_idx": chosen,
                "diag_share": round(diagonal_share, 4),
                "n_sigma_excluded": attrs["n_sigma_excluded"],
                "degenerate_warning": diagonal_share > DIAGONAL_WARNING,
                "expvar_pct_top3": top3["expvar_pct"].tolist(),
                "period_months_top3": top3["period_months"].tolist(),
                "period_type_top3": top3["period_type"].tolist(),
                "seconds": round(elapsed, 1),
            })

table = pd.DataFrame(summary_rows)
summary_path = RESULTS_DIR / "summary.csv"
table.to_csv(summary_path, index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
print("\n=== Summary of all runs ===")
print(table.to_string(index=False))
print("saved:", summary_path)
