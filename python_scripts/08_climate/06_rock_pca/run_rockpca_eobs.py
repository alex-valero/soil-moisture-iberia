"""
ROCK PCA on the standardized monthly anomalies (zanom) of E-OBS precipitation (rr), mean temperature (tg)
and maximum temperature (tx). Run AFTER make_eobs_anomalies.py.

Same configuration as the ROCK PCA of soil moisture (04_rock_pca/run_rockpca_anomalias.py): n_rot=20,
n_pow=1 (Varimax), n_sig=100, kernel and kurtosis as in the paper, exclusion of degenerate sigmas,
Iberia mask. Precipitation is run twice: with all pixels and without the 56 pixels far from every rain
gauge (decided on 10-nov-2026). The 19 pixels of the mask without E-OBS data are NaN, so they are
left out in every run.

For each run it prints the summary of the components and the SIGMA CHECK (share of the kernel on its
diagonal for the chosen sigma), as for soil moisture.

Output:
    Data\\climate\\processed\\rock_pca_results\\eobs_<var>_monthly_zanom[_without_flagged]_rockpca.nc
    figures\\climate\\rock_pca\\  (overview and kurtosis diagnostics of each run)

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\06_rock_pca\\run_rockpca_eobs.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows: plt.show() inside RockPCARun does nothing
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from rock_pca import RockPCARun  # noqa: E402

# ---------------- settings ----------------
# run name -> (variable, mask file, label)
MASK_WITHOUT_FLAGGED = config.CLIMATE_ANOMALIES / "iberia_mask_without_far_from_stations.nc"
RUNS = {
    "eobs_rr_monthly_zanom": ("rr", config.IBERIA_MASK, "E-OBS precipitation monthly zanom"),
    "eobs_rr_monthly_zanom_without_flagged": ("rr", MASK_WITHOUT_FLAGGED,
                                              "E-OBS precipitation monthly zanom, without flagged pixels"),
    "eobs_tg_monthly_zanom": ("tg", config.IBERIA_MASK, "E-OBS mean temperature monthly zanom"),
    "eobs_tx_monthly_zanom": ("tx", config.IBERIA_MASK, "E-OBS maximum temperature monthly zanom"),
}
MAKE_PLOTS = True
N_ROT, N_POW, N_SIG = 20, 1, 100
DIAGONAL_WARNING = 0.2
FIG_DIR = config.FIGURES_DIR / "climate" / "rock_pca"

# ---------------- steps ----------------
config.CLIMATE_ROCKPCA_RESULTS.mkdir(parents=True, exist_ok=True)
for run_name in RUNS:
    variable, mask_path, label = RUNS[run_name]
    run = RockPCARun(name=label, nc_path=str(config.CLIMATE_ANOMALIES / f"eobs_{variable}_monthly_zanom.nc"),
                     var_name=variable, time_dim="time", fig_dir=str(FIG_DIR), mask_path=str(mask_path),
                     n_rot=N_ROT, n_pow=N_POW, n_sig=N_SIG)
    run.fit()
    print(f"\n=== {label} ===")
    print(run.component_summary().to_string())

    # Sigma check: share of the kernel on its diagonal for the chosen sigma
    attrs = run.result_ds.attrs
    chosen = int(np.argmin(np.abs(run._sigmas - attrs["optimal_sigma"])))
    diagonal_share = float(run._diag_share[chosen])
    first_four = np.round(run._diag_share[:4], 3).tolist()
    print(f"[sigma check] chosen idx={chosen}, c={attrs['optimal_rot']}, valid pixels={attrs['n_valid_pixels']}; "
          f"diagonal share of the chosen sigma = {diagonal_share:.3f}; first 4 sigmas: {first_four}; "
          f"excluded: {attrs['n_sigma_excluded']}")
    if diagonal_share > DIAGONAL_WARNING:
        print("   WARNING: the chosen sigma has a dominant diagonal (>0.2): the kernel is close to "
              "degeneracy; a single month weighs a lot. Distrust this run (c and kurtosis).")

    run.save(str(config.CLIMATE_ROCKPCA_RESULTS / f"{run_name}_rockpca.nc"))
    if MAKE_PLOTS:
        run.plot_overview(n=6)
        run.plot_kurtosis_diagnostics()
        plt.close("all")
