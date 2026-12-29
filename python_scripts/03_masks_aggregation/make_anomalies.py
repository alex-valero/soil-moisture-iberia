"""
Deseasonalized monthly anomalies (ERA5-Land and ESA CCI SM) for ROCK-PCA.

WHAT IT DOES (and why)
----------------------
For EACH PIXEL and EACH CALENDAR MONTH (January, February, ...) it computes the mean over
the 15 years 2010-2024 ("monthly climatology") and subtracts it from the series:

    anom(t, y, x) = sm(t, y, x) - clim(month(t), y, x)

It uses the climatology of the product ITSELF (ERA5-Land with ERA5-Land, CCI with CCI):
the two products have different absolute biases, so they are never mixed.

Two versions (saved to separate files, nothing existing is overwritten):
  * "anom"  : anomaly in physical units (m3/m3). MAIN.
  * "zanom" : anomaly divided by ONE standard deviation per pixel (that of its own
              anomalies). Robustness VARIANT. A single std per pixel (not one per month)
              so as not to amplify the low-variability months.

CHECKS (printed and saved in a figure; figure text is kept in Spanish):
  1. The mean of the anomalies of each calendar month is 0 (by construction).
  2. The spectrum of the regional mean has no peaks at 12 and 6 months.
  3. Fraction of variance that was seasonal (variance of the climatology / total variance).

No existing file is modified. No dependencies beyond numpy/xarray/matplotlib.
"""
import os
import numpy as np
import xarray as xr

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------- paths (from config.py; can be overridden with ROCK_BASE) -------------
BASE = str(config.PROCESSED)
MONTHLY_DIR = os.path.join(BASE, "aggregated", "monthly")
OUT_DIR = os.path.join(BASE, "aggregated", "monthly_anomalies")
MASK_PATH = os.path.join(BASE, "masks", "iberia_mask.nc")
FIG_DIR = str(config.FIGURES_DIR / "rock_pca" / "05_comprobaciones")

# name, file, variable, time dimension (as in the notebook)
DATASETS = {
    "era5": ("era5_monthly.nc", "swvl1_daily_mean", "day"),
    "cci": ("cci_monthly.nc", "sm", "time"),
}


def anomalies(da: xr.DataArray, time_dim: str):
    """Returns (anom, clim_per_month, std_pixel). da: (time, lat, lon) with the mask already applied."""
    months = da[time_dim].dt.month
    clim = da.groupby(months).mean(time_dim, skipna=True)          # (month, lat, lon)
    anom = da.groupby(months) - clim                               # subtract per calendar month
    anom = anom.drop_vars("month", errors="ignore")
    std_pix = anom.std(time_dim, skipna=True)                      # one std per pixel
    return anom, clim, std_pix


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    mask = xr.open_dataset(MASK_PATH)["iberia_mask"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, (key, (fname, var, tdim)) in enumerate(DATASETS.items()):
        ds = xr.open_dataset(os.path.join(MONTHLY_DIR, fname))
        da = ds[var].transpose(tdim, "lat", "lon").astype("float64")
        assert np.allclose(mask["lat"].values, da["lat"].values) and np.allclose(mask["lon"].values, da["lon"].values), \
            "the mask is not on the same grid as the data"
        da = da.where(mask.values[None] == 1)
        n = da.sizes[tdim]
        assert n == 180, f"expected 180 months, got {n}"

        anom, clim, std_pix = anomalies(da, tdim)
        zanom = anom / std_pix

        # ---- check 1: mean per calendar month = 0
        m1 = anom.groupby(anom[tdim].dt.month).mean(tdim, skipna=True)
        print(f"[{key}] (1) max |mean per calendar month| = {float(np.abs(m1).max()):.2e}  (should be ~0)")

        # ---- check 3: seasonal / total variance (per pixel and mean over pixels)
        v_tot = da.var(tdim, skipna=True)
        v_anom = anom.var(tdim, skipna=True)
        frac_seas = float(((v_tot - v_anom) / v_tot).mean(skipna=True))
        print(f"[{key}] (3) fraction of variance that was seasonal (mean over pixels) = {100*frac_seas:.1f} %")
        print(f"[{key}]     per-pixel std of anomalies: min {float(std_pix.min()):.4f}  "
              f"median {float(std_pix.median()):.4f}  max {float(std_pix.max()):.4f}")

        # ---- check 2: spectrum of the regional mean (original vs anomaly)
        def spec(x):
            x = np.asarray(x) - np.mean(x)
            f = np.fft.rfftfreq(len(x), d=1.0)                    # cycles/month
            return f[1:], np.abs(np.fft.rfft(x))[1:] ** 2 / len(x)
        reg_o = da.mean(["lat", "lon"], skipna=True).values
        reg_a = anom.mean(["lat", "lon"], skipna=True).values
        fo, so = spec(reg_o)
        fa, sa = spec(reg_a)
        i12 = int(np.argmin(np.abs(fo - 1 / 12)))
        print(f"[{key}] (2) power at 12 months (regional mean): original {so[i12]:.3e} -> anomaly {sa[i12]:.3e} "
              f"({100*sa[i12]/so[i12]:.2f} % of the original)")
        i6 = int(np.argmin(np.abs(fo - 1 / 6)))
        print(f"[{key}]     power at 6 months: original {so[i6]:.3e} -> anomaly {sa[i6]:.3e} "
              f"({100*sa[i6]/so[i6]:.2f} % of the original)")

        ax = axes[row, 0]
        ax.plot(da[tdim].values, reg_o, lw=1, label="original")
        ax.plot(da[tdim].values, reg_a, lw=1, label="anomalía")
        ax.set_title(f"{key.upper()} media regional"); ax.legend(fontsize=8)
        ax = axes[row, 1]
        ax.semilogy(1 / fo, so, label="original"); ax.semilogy(1 / fa, sa, label="anomalía")
        ax.set_xlim(2, 90); ax.axvline(12, c="k", ls=":", lw=.8); ax.axvline(6, c="k", ls=":", lw=.8)
        ax.set_xlabel("periodo (meses)"); ax.set_title(f"{key.upper()} espectro de la media regional"); ax.legend(fontsize=8)

        # ---- save (same variable and time dimension as the original, for RockPCARun)
        for tag, arr, longname in (("anom", anom, "monthly anomaly vs own calendar-month climatology 2010-2024"),
                                   ("zanom", zanom, "anomaly divided by per-pixel std of the anomalies")):
            out = arr.rename(var).astype("float64").to_dataset()
            out[var].attrs.update(long_name=longname)
            out.attrs.update(source=fname, processing="calendar-month climatology removed per pixel (own product)",
                             mask_applied="iberia_mask applied (n=1000)")
            path = os.path.join(OUT_DIR, f"{key}_monthly_{tag}.nc")
            out.to_netcdf(path)
            print(f"[{key}] saved: {path}")
    fig.tight_layout()
    fp = os.path.join(FIG_DIR, "desestacionalizacion_comprobaciones.png")
    fig.savefig(fp, dpi=150)
    print("checks figure:", fp)


if __name__ == "__main__":
    main()
