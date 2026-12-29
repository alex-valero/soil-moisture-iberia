"""
RockPCARun: our own glue code around the vendored ROCK-PCA implementation
(rock.py / rotation.py, adapted from https://github.com/DiegoBueso/ROCK-PCA).
Those two files are NOT included in this repository: see README.md in this folder.

This module is NOT part of the original paper/repo - it is written for
this TFM to:
  1. Load one aggregated soil-moisture NetCDF (ERA5-Land or CCI, monthly
     or dekad) and turn it into the (t, ny, nx) cube that rock() expects.
  2. Call rock() with the chosen search bounds (n_rot, n_pow, n_sig).
  3. Wrap the raw numpy outputs back into a labeled xarray.Dataset (with
     real lat/lon/time coordinates) so results are self-describing and
     easy to compare across the 4 runs (ERA5/CCI x monthly/dekad).
  4. Provide plotting helpers (cartopy spatial maps, PC time series,
     kurtosis diagnostics, scree plot) consistent with the rest of the
     project's plotting conventions.

Usage (see 04_rock_pca/rock_pca_exploration.ipynb for the full comparison):

    run = RockPCARun(
        name="ERA5 monthly",
        nc_path=r"...\\aggregated\\monthly\\era5_monthly.nc",
        var_name="swvl1_daily_mean",
        time_dim="day",
        n_rot=20, n_pow=10, n_sig=100,  # same search bounds Bueso et al. (2020) used
                                        # for all their real-data experiments (GPP/SM/SST)
        mask_path=r"...\\masks\\iberia_mask.nc",   # Iberia + Balearics only
        fig_dir=r"...\\figures\\rock_pca",         # every figure also saved as PNG
    )
    run.fit()
    run.component_summary()          # %, dominant period, pairs, significant area
    run.plot_overview(n=6)
    run.plot_kurtosis_diagnostics()
    compare_runs(run_era5, run_cci)  # amplitude-map correlation ERA5 vs CCI
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import os
import time
import pandas as pd

PAD = 1.0  # degrees, map extent padding (same convention as check_valid_data_mask.py)
DAYS_PER_MONTH = 365.25 / 12.0


def _period_label(period_months, record_months=None):
    """Rough name for a dominant period (Bueso et al. 2018/2020 label their
    components as annual (12 m), "resonances" of it (6 m, 4 m) or
    interannual (several years)). A dominant period of at least half the
    record length cannot be told apart from a slow drift with only 15
    years of data: labelled "trend-like" (candidate for Mann-Kendall)."""
    if record_months is not None and period_months >= 0.5 * record_months:
        return "trend-like"
    if 10 <= period_months <= 14:
        return "annual"
    if 5 <= period_months < 7:
        return "semiannual"
    if 3.5 <= period_months < 4.6:
        return "4-month"
    if 2.6 <= period_months < 3.5:
        return "3-month"
    if period_months > 18:
        return "interannual"
    return "other"


def dominant_period_months(pc_real, pc_imag, dt_months=1.0):
    """Dominant period (months) of one component, from the periodogram of its
    complex (analytic) series pc_real + i * pc_imag: mean removed, positive
    frequencies only. dt_months is the time step in months (1 for monthly data)."""
    z = np.asarray(pc_real) + 1j * np.asarray(pc_imag)
    z = z - z.mean()
    spec = np.abs(np.fft.fft(z)) ** 2
    f = np.fft.fftfreq(len(z), d=dt_months)
    pos = f > 0
    return float(1.0 / f[pos][np.argmax(spec[pos])])


class RockPCARun:
    def __init__(self, name, nc_path, var_name, time_dim,
                 n_rot=20, n_pow=10, n_sig=100,
                 kernel_variant="matlab", kurtosis_variant="paper",
                 min_power=1,
                 mask_path=None, mask_var="iberia_mask",
                 phase_reference=True,
                 fig_dir=None,
                 exclude_degenerate_sigma=True,
                 degenerate_diag_share=0.5):
        """
        Parameters
        ----------
        name : str
            Short label for this run, e.g. "ERA5 monthly" - used in plot
            titles and when comparing runs.
        nc_path : str
            Path to the aggregated NetCDF (already masked with the common
            valid-pixel mask, n=1173 - see aggregate_temporal.py).
        var_name : str
            Data variable to feed into ROCK-PCA (e.g. "swvl1_daily_mean"
            for ERA5-Land, "sm" for CCI).
        time_dim : str
            Name of the time dimension in the file ("day" for ERA5,
            "time" for CCI).
        n_rot, n_pow, n_sig : int
            Search bounds passed straight to rock() - see rock.py
            docstring. These are NOT the final number of components/power
            used; rock() searches within these bounds and picks the
            combination that maximizes kurtosis of the rotated PCs.
        kernel_variant : {"matlab", "port"}
            Kernel used by rock() - "matlab" (default) is the authors'
            reference implementation / paper kernel; "port" reproduces the
            original Python port (splits every oscillation into a
            quadrature pair). See the header of rock.py.
        kurtosis_variant : {"paper", "matlab", "port"}
            Kurtosis expression used to choose sigma, c and p - "paper"
            (default) is the formula of Sec. III-A. See rock.py header.
        min_power : int
            Smallest Promax power searched (1 = rotation always applied,
            as in Algorithm 1; 0 = original port). See rock.py header.
            To reproduce the ORIGINAL port exactly: kernel_variant="port",
            kurtosis_variant="port", min_power=0.
        mask_path, mask_var : str, optional
            Extra spatial mask applied on top of the one already in the
            file (pixels where mask_var != 1 are set to NaN). Used for
            masks/iberia_mask.nc (Iberian Peninsula + Balearics, n=1000),
            built by make_iberia_mask.py.
        phase_reference : bool
            ADDED post-processing (not in rock()/the paper, display only):
            rotate each complex component by a constant angle so that the
            amplitude-weighted mean spatial phase is 0. The decomposition
            is unchanged (PC(t)*S_j is identical); what changes is that
            Re(PC(t)) then reads directly as the signal at a "typical"
            pixel of that mode (positive = wetter than its mean), and the
            phase map shows deviations from that typical timing. Without
            it, the global phase of each complex eigenvector is arbitrary.
        fig_dir : str, optional
            If given, every figure is also saved there as PNG (file name
            built from the run name and the plot type).
        """
        self.name = name
        self.nc_path = nc_path
        self.var_name = var_name
        self.time_dim = time_dim
        self.n_rot = n_rot
        self.n_pow = n_pow
        self.n_sig = n_sig
        self.kernel_variant = kernel_variant
        self.kurtosis_variant = kurtosis_variant
        self.exclude_degenerate_sigma = exclude_degenerate_sigma
        self.degenerate_diag_share = degenerate_diag_share
        self.min_power = min_power
        self.mask_path = mask_path
        self.mask_var = mask_var
        self.phase_reference = phase_reference
        self.fig_dir = fig_dir

        self.raw_ds = None      # input Dataset, filled by load()
        self.result_ds = None   # results Dataset, filled by fit()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load(self):
        print(f"[{self.name}] Loading {self.nc_path} ...")
        ds = xr.open_dataset(self.nc_path)
        self.raw_ds = ds
        return ds

    def _build_cube(self):
        """Return (cube, lat, lon, time_values) with cube shape (t, nlat, nlon)."""
        ds = self.raw_ds
        da = ds[self.var_name]
        # Make sure dims are ordered (time, lat, lon) regardless of how
        # they were stored.
        da = da.transpose(self.time_dim, "lat", "lon")
        if self.mask_path is not None:
            mask = xr.open_dataset(self.mask_path)[self.mask_var]
            # the mask must be on exactly the same lat/lon grid - fail loudly otherwise
            assert (mask.sizes["lat"] == da.sizes["lat"] and mask.sizes["lon"] == da.sizes["lon"]
                    and np.allclose(mask["lat"].values, da["lat"].values)
                    and np.allclose(mask["lon"].values, da["lon"].values)), \
                f"mask grid in {self.mask_path} does not match the data grid"
            da = da.where(mask.values[None, :, :] == 1)
        cube = da.values.astype(np.float64)
        lat = ds["lat"].values
        lon = ds["lon"].values
        time_values = ds[self.time_dim].values
        n_valid = int(np.sum(~np.isnan(cube[0])))
        print(f"[{self.name}] Cube shape (t, lat, lon) = {cube.shape}, "
              f"valid pixels (from mask, t=0) = {n_valid}")
        return cube, lat, lon, time_values

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self):
        # rock.py is not included in this repository (the original code has no licence)
        try:
            from .rock import rock
        except ImportError as error:
            raise ImportError("rock_pca/rock.py and rock_pca/rotation.py are not included in this repository. "
                              "See python_scripts/rock_pca/README.md to obtain them.") from error

        if self.raw_ds is None:
            self.load()
        cube, lat, lon, time_values = self._build_cube()

        print(f"[{self.name}] Running rock(n_rot={self.n_rot}, "
              f"n_pow={self.n_pow}, n_sig={self.n_sig}, "
              f"kernel={self.kernel_variant!r}, kurtosis={self.kurtosis_variant!r}, "
              f"min_power={self.min_power}) ...")
        (data_proj, pcs, expvar, optimal_sig, optimal_kernel,
         optimal_rot, optimal_pow, kurtosis_sigma_rot, kurtosis_power,
         data_proj_complex, sigmas, sigma_valid, diag_share) = rock(
            cube, self.n_rot, self.n_pow, self.n_sig,
            kernel_variant=self.kernel_variant,
            kurtosis_variant=self.kurtosis_variant,
            min_power=self.min_power,
            exclude_degenerate_sigma=self.exclude_degenerate_sigma,
            degenerate_diag_share=self.degenerate_diag_share,
        )

        # ADDED (display convention, see __init__ docstring): remove the
        # arbitrary global phase of each complex component. PC*S is left
        # exactly unchanged, so nothing about the decomposition changes.
        phase_rotation = np.zeros(optimal_rot)
        if self.phase_reference:
            for k in range(optimal_rot):
                phi0 = np.angle(np.nansum(data_proj_complex[k]))
                phase_rotation[k] = phi0
                data_proj_complex[k] = data_proj_complex[k] * np.exp(-1j * phi0)
                pcs[:, k] = pcs[:, k] * np.exp(1j * phi0)
            data_proj = data_proj_complex.real

        # ADDED: significance mask as in Bueso et al. (2020), Sec. IV-A:
        # "significance threshold the median of the spatial amplitude with
        # one positive standard deviation".
        amp_all = np.abs(data_proj_complex)
        thr = np.nanmedian(amp_all, axis=(1, 2)) + np.nanstd(amp_all, axis=(1, 2))
        significant = amp_all > thr[:, None, None]
        significant = np.where(np.isnan(amp_all), np.nan, significant.astype(float))

        # time step in months (1 for monthly, ~1/3 for dekad) for periods
        # (mean step over the whole record: months have 28-31 days, so the
        # median step would be biased towards 31 days)
        tv = np.asarray(time_values)
        if np.issubdtype(tv.dtype, np.datetime64):
            span_days = (tv[-1] - tv[0]).astype("timedelta64[s]").astype(float) / 86400.0
            self._dt_months = span_days / (len(tv) - 1) / DAYS_PER_MONTH
        else:
            self._dt_months = 1.0
        self._record_months = self._dt_months * len(tv)

        comp = np.arange(optimal_rot)
        # pcs comes out of rock() as shape (nt, optimal_rot) - time first,
        # component second (see rock.py: `pcs = power_pcs[idx_optimal_pow,:,:]`,
        # itself built as (n_sig, nt, n_rot)). Transpose to (component, time)
        # to match our own (component, ...) convention used for spatial_pattern.
        pcs_ct = pcs.T
        result_ds = xr.Dataset(
            data_vars={
                # Spatial patterns: real-valued (rock()'s own original
                # output - see rock.py). Kept for continuity/comparison
                # with the "flattened" map most people would plot.
                "spatial_pattern": (("component", "lat", "lon"), data_proj),
                # Full complex spatial projection, decomposed into
                # amplitude/phase - this is what reproduces Figs. 4-6 of
                # the TGRS 2020 paper (amplitude = "how strongly this
                # pixel participates in this mode"; phase = timing/lag
                # relative to the rest of the domain).
                "spatial_amplitude": (("component", "lat", "lon"), np.abs(data_proj_complex)),
                "spatial_phase": (("component", "lat", "lon"), np.angle(data_proj_complex)),
                # Temporal PCs: complex (Hilbert-domain). Store amplitude
                # and phase (more directly interpretable) plus raw
                # real/imag for anyone who wants to work with the
                # complex values directly.
                "pc_real": (("component", self.time_dim), pcs_ct.real),
                "pc_imag": (("component", self.time_dim), pcs_ct.imag),
                "pc_amplitude": (("component", self.time_dim), np.abs(pcs_ct)),
                "pc_phase": (("component", self.time_dim), np.angle(pcs_ct)),
                "explained_variance": (("component",), expvar),
                # ADDED (not in rock()'s own output): expvar as returned by
                # rock() is an unnormalized magnitude (see Bueso et al. 2020,
                # Section III-B: after the Promax rotation breaks Vh.Vh=I,
                # "we also need a normalization"). The paper's own figures
                # (e.g. Fig. 4/5: "PC1(70.5%)") show these values normalized
                # to sum to 100% across the *retained* components - that
                # normalization is computed here for display purposes only,
                # it changes nothing about which components were selected.
                "explained_variance_pct": (("component",), 100.0 * expvar / expvar.sum()),
                # ADDED: see fit() - amplitude > median + 1 std (paper Sec. IV-A)
                "amplitude_significant": (("component", "lat", "lon"), significant),
                "amplitude_threshold": (("component",), thr),
                # ADDED: constant angle removed from each component (0 if
                # phase_reference=False) - kept for full traceability.
                "phase_rotation": (("component",), phase_rotation),
            },
            coords={
                "component": comp,
                "lat": lat,
                "lon": lon,
                self.time_dim: time_values,
            },
            attrs={
                "run_name": self.name,
                "source_file": self.nc_path,
                "variable": self.var_name,
                "n_rot_searched": self.n_rot,
                "n_pow_searched": self.n_pow,
                "n_sig_searched": self.n_sig,
                "optimal_rot": int(optimal_rot),
                "optimal_pow": int(optimal_pow),
                "optimal_sigma": float(optimal_sig),
                "kernel_variant": self.kernel_variant,
                "kurtosis_variant": self.kurtosis_variant,
                "min_power": int(self.min_power),
                "exclude_degenerate_sigma": int(self.exclude_degenerate_sigma),
                "n_sigma_excluded": int(np.sum(~sigma_valid)),
                "extra_mask": f"{self.mask_path}:{self.mask_var}" if self.mask_path else "none",
                "n_valid_pixels": int(np.sum(~np.isnan(cube[0]))),
                "phase_reference": ("amplitude-weighted mean spatial phase set to 0 "
                                    "per component (display convention)"
                                    if self.phase_reference else "none (arbitrary global phase)"),
                "method": (
                    "ROCK-PCA (Bueso, Piles & Camps-Valls 2020, IEEE TGRS, "
                    "doi:10.1109/TGRS.2020.2969813), implementation adapted "
                    "from https://github.com/DiegoBueso/ROCK-PCA"
                ),
            },
        )
        # keep the diagnostic arrays as plain numpy attributes (not part
        # of the saved NetCDF variables, since they don't share the
        # component/time/lat/lon coordinate system) for the diagnostic
        # plot below.
        self._kurtosis_sigma_rot = kurtosis_sigma_rot
        self._kurtosis_power = kurtosis_power
        self._optimal_kernel = optimal_kernel
        self._sigmas = sigmas
        self._sigma_valid = sigma_valid
        self._diag_share = diag_share

        n_nan = []   # components with non-finite values
        for k in range(optimal_rot):
            if not np.all(np.isfinite(pcs[:, k])) or not np.isfinite(expvar[k]):
                n_nan.append(k)
        if n_nan or np.isnan(data_proj_complex[0]).all():
            print(f"[{self.name}] WARNING: non-finite output in components {n_nan}; "
                  f"optimal_sig={optimal_sig:.4g}, sigmas excluded={int(np.sum(~sigma_valid))}, "
                  f"diag_share[:3]={np.round(diag_share[:3], 3)}")
        self.result_ds = result_ds
        print(f"[{self.name}] Done. optimal_sigma={optimal_sig:.4g}, "
              f"optimal_rot={optimal_rot}, optimal_pow={optimal_pow}")
        return result_ds

    def save(self, out_path):
        assert self.result_ds is not None, "call .fit() first"
        # Complex-valued netCDF is not universally supported by the
        # NetCDF4 backend, so we save the real/imag/amplitude/phase
        # decomposition already computed above (no information lost).
        encoding = {}
        for variable in self.result_ds.data_vars:
            encoding[variable] = {"zlib": True, "complevel": 4}
        self.result_ds.to_netcdf(out_path, encoding=encoding)
        print(f"[{self.name}] Saved: {out_path}")

    # ------------------------------------------------------------------
    # Summary / interpretation helpers
    # ------------------------------------------------------------------
    def dominant_period(self, component):
        """Dominant period (months) of one PC, from the periodogram of the
        complex (analytic) series - positive frequencies only, mean
        removed. This is how Bueso et al. (2018, 2020) name components
        (12 m = annual, 6/4 m = "resonances", years = interannual).
        Resolution is limited by the record length (15 yr): long periods
        are approximate (e.g. 180, 90, 60, 45, 36 months are neighbours)."""
        assert self.result_ds is not None, "call .fit() first"
        return dominant_period_months(self.result_ds["pc_real"].sel(component=component).values,
                                      self.result_ds["pc_imag"].sel(component=component).values,
                                      self._dt_months)

    def component_summary(self, pair_tol_pct=0.5, pair_min_corr=0.95):
        """One row per component: explained variance (%), dominant period,
        its rough name, % of the valid area where the amplitude is
        significant (paper's median + 1 std rule), and - as a check - any
        other component that looks like its quadrature twin (almost the
        same % AND almost identical amplitude map; with kernel_variant=
        "matlab" there should normally be none)."""
        assert self.result_ds is not None, "call .fit() first"
        ds = self.result_ds
        pct = ds["explained_variance_pct"].values
        amp = ds["spatial_amplitude"].values
        valid = ~np.isnan(amp[0])
        n = ds.sizes["component"]
        rows = []
        for k in range(n):
            twins = []
            for j in range(n):
                if j == k or abs(pct[j] - pct[k]) > pair_tol_pct:
                    continue
                r = np.corrcoef(amp[k][valid], amp[j][valid])[0, 1]
                if r >= pair_min_corr:
                    twins.append(j)
            if not valid.any() or np.isnan(pct[k]):
                rows.append({"component": k, "expvar_pct": float("nan"),
                             "period_months": float("nan"), "period_type": "NaN (failed)",
                             "significant_area_pct": float("nan"), "quadrature_twin": ""})
                continue
            per = self.dominant_period(k)
            sig = ds["amplitude_significant"].sel(component=k).values
            rows.append({
                "component": k,
                "expvar_pct": round(float(pct[k]), 2),
                "period_months": round(per, 1),
                "period_type": _period_label(per, self._record_months),
                "significant_area_pct": round(100.0 * float(np.nansum(sig)) / int(valid.sum()), 1),
                "quadrature_twin": ",".join(map(str, twins)) if twins else "",
            })
        return pd.DataFrame(rows).set_index("component")

    def _finish(self, fig, save_path, default_name):
        """Save the figure (if save_path is given, or fig_dir was set in
        __init__) and show it."""
        path = save_path
        if path is None and self.fig_dir is not None:
            os.makedirs(self.fig_dir, exist_ok=True)
            safe = self.name.replace(" ", "_").replace("/", "-")
            path = os.path.join(self.fig_dir, f"{safe}_{default_name}.png")
        if path is not None:
            # ADDED (1 oct 2026): on Windows, opening the PNG for writing sometimes fails
            # with "OSError: [Errno 22] Invalid argument" (the file is momentarily locked,
            # e.g. by an antivirus scan or a preview pane) and succeeds if tried again.
            # Retry a few times; if it still fails, warn and carry on so the figure is
            # still shown. Nothing about the figure or the computation changes.
            for attempt in range(1, 4):
                try:
                    fig.savefig(path, dpi=200, bbox_inches="tight")
                    print(f"[{self.name}] figure saved: {path}")
                    break
                except OSError as err:
                    if attempt < 3:
                        time.sleep(1.0)
                    else:
                        print(f"[{self.name}] WARNING: could not save {path} "
                              f"after 3 attempts ({err}); figure shown but not saved.")
        plt.show()

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def plot_spatial_pattern(self, component=0, ax=None, cmap="RdBu_r", save_path=None):
        """Map of the spatial loading pattern for one component.

        Uses a diverging colormap centered at 0 (unlike the sequential
        YlGnBu used for raw soil-moisture maps elsewhere in this
        project) because these are PCA loadings, not physical soil
        moisture values - sign and scale are arbitrary (standard PCA
        indeterminacy), only the spatial structure is meaningful.
        """
        assert self.result_ds is not None, "call .fit() first"
        da = self.result_ds["spatial_pattern"].sel(component=component)
        lat = self.result_ds["lat"].values
        lon = self.result_ds["lon"].values
        extent = [lon.min() - PAD, lon.max() + PAD, lat.min() - PAD, lat.max() + PAD]

        created_fig = ax is None
        if created_fig:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

        vmax = float(np.nanmax(np.abs(da.values)))
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.coastlines(resolution="10m", linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8)
        im = ax.pcolormesh(lon, lat, da.values, vmin=-vmax, vmax=vmax, cmap=cmap,
                            shading="auto", transform=ccrs.PlateCarree(), zorder=1)
        pct = float(self.result_ds["explained_variance_pct"].sel(component=component))
        ax.set_title(f"{self.name} - component {component} ({pct:.1f}%)", fontsize=10)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False

        if created_fig:
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08)
            self._finish(fig, save_path, f"comp{component}_real")
        return im

    def plot_top_components(self, n=6, cmap="RdBu_r", n_cols=3, save_path=None):
        """Overview grid of the n leading components (by explained variance).

        Reuses plot_spatial_pattern(ax=...) for each panel - no separate
        drawing logic, so this can never drift from the single-component
        plot. Meant as a first pass to decide which components are worth
        looking at; for those, zoom in individually with
        plot_spatial_pattern() / plot_spatial_amplitude_phase() /
        plot_temporal_component() (component index is the same in both).
        """
        assert self.result_ds is not None, "call .fit() first"
        n_total = self.result_ds.sizes["component"]
        n = min(n, n_total)
        n_cols = min(n_cols, n)
        n_rows = int(np.ceil(n / n_cols))

        fig = plt.figure(figsize=(4.5 * n_cols, 4 * n_rows))
        for i in range(n):
            ax = fig.add_subplot(n_rows, n_cols, i + 1, projection=ccrs.PlateCarree())
            im = self.plot_spatial_pattern(component=i, ax=ax, cmap=cmap)
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.1)

        fig.suptitle(f"{self.name} - top {n} of {n_total} components (by explained variance)",
                     fontsize=12)
        plt.tight_layout()
        self._finish(fig, save_path, f"top{n}_real")

    def plot_overview(self, n=6, spatial_cmap="RdBu_r", amp_cmap="viridis",
                      phase_cmap="twilight", mask_significant=False, save_path=None):
        """Automatic grid: for the n leading components (by explained
        variance), one row each with:
          1. spatial_pattern - the REAL part of the complex spatial
             projection (explicitly labelled "Re(...)" below to remove any
             ambiguity about what this is - see plot_spatial_pattern()).
          2. spatial amplitude
          3. spatial phase
          4. temporal component: Re(PC) and its amplitude |PC(t)|, as two
             separate (non-mirrored) lines - NOT the +-amplitude envelope
             we used before, which visually doubled the amplitude line.
        Reproduces the per-component layout of Fig. 6 in Bueso et al.
        (2020) for several components at once, instead of calling
        plot_spatial_pattern() / plot_spatial_amplitude_phase() /
        plot_temporal_component() one component at a time.

        mask_significant=True hides amplitude/phase outside the paper's
        significance mask (amplitude > median + 1 std; Fig. 5 style).
        Row titles include the dominant period of each PC.
        """
        assert self.result_ds is not None, "call .fit() first"
        ds = self.result_ds
        n_total = ds.sizes["component"]
        n = min(n, n_total)

        lat = ds["lat"].values
        lon = ds["lon"].values
        extent = [lon.min() - PAD, lon.max() + PAD, lat.min() - PAD, lat.max() + PAD]
        t = ds[self.time_dim].values
        pct = ds["explained_variance_pct"].values

        fig = plt.figure(figsize=(17, 3.0 * n))
        for row in range(n):
            amp = ds["spatial_amplitude"].sel(component=row).values
            phase = ds["spatial_phase"].sel(component=row).values
            if mask_significant:
                sig = ds["amplitude_significant"].sel(component=row).values == 1
                amp = np.where(sig, amp, np.nan)
                phase = np.where(sig, phase, np.nan)
            per = self.dominant_period(row)
            pc_real = ds["pc_real"].sel(component=row).values
            pc_amp = ds["pc_amplitude"].sel(component=row).values

            ax_real = fig.add_subplot(n, 4, row * 4 + 1, projection=ccrs.PlateCarree())
            ax_amp = fig.add_subplot(n, 4, row * 4 + 2, projection=ccrs.PlateCarree())
            ax_phase = fig.add_subplot(n, 4, row * 4 + 3, projection=ccrs.PlateCarree())
            ax_t = fig.add_subplot(n, 4, row * 4 + 4)

            # Reuse plot_spatial_pattern() itself for the real-part panel -
            # same code path as the standalone/top_components version, so
            # it can never show something different here by mistake.
            im0 = self.plot_spatial_pattern(component=row, ax=ax_real, cmap=spatial_cmap)
            fig.colorbar(im0, ax=ax_real, orientation="vertical", fraction=0.046)
            ax_real.set_title(f"comp {row} ({pct[row]:.1f}%) - Re(spatial pattern)", fontsize=9)

            for ax in (ax_amp, ax_phase):
                ax.set_extent(extent, crs=ccrs.PlateCarree())
                ax.coastlines(resolution="10m", linewidth=0.6)
                ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.6)

            im1 = ax_amp.pcolormesh(lon, lat, amp, cmap=amp_cmap, shading="auto",
                                     transform=ccrs.PlateCarree(), zorder=1)
            fig.colorbar(im1, ax=ax_amp, orientation="vertical", fraction=0.046)
            ax_amp.set_title(f"comp {row} - amplitude" + (" (significant)" if mask_significant else ""),
                             fontsize=9)

            im2 = ax_phase.pcolormesh(lon, lat, phase, cmap=phase_cmap, vmin=-np.pi, vmax=np.pi,
                                       shading="auto", transform=ccrs.PlateCarree(), zorder=1)
            fig.colorbar(im2, ax=ax_phase, orientation="vertical", fraction=0.046)
            ax_phase.set_title(f"comp {row} - phase", fontsize=9)

            # Re(PC) and |PC(t)| as two ordinary lines - not a mirrored
            # +-envelope, so nothing looks "doubled".
            ax_t.plot(t, pc_real, color="#2166AC", linewidth=1.0, label="Re(PC)")
            ax_t.plot(t, pc_amp, color="#B2182B", linewidth=1.0, linestyle="--", label="|PC|")
            ax_t.axhline(0, color="grey", linewidth=0.5)
            ax_t.legend(fontsize=7, loc="upper right")
            ax_t.set_title(f"comp {row} - temporal (period ~{per:.1f} m, {_period_label(per, self._record_months)})",
                           fontsize=9)

        fig.suptitle(f"{self.name} - top {n} of {n_total} components "
                     f"(real / amplitude / phase / temporal)", fontsize=12)
        plt.tight_layout()
        self._finish(fig, save_path, f"overview_top{n}" + ("_sig" if mask_significant else ""))

    def plot_spatial_amplitude_phase(self, component=0, save_path=None):
        """Two-panel map: amplitude (top) and phase (bottom) of the
        complex spatial pattern for one component - reproduces the style
        of Fig. 6 (top two rows) in the TGRS 2020 paper.

        Amplitude: sequential colormap (0 = doesn't participate in this
        mode, higher = stronger participation). Phase: cyclic colormap
        (-pi to pi) since phase wraps around.
        """
        assert self.result_ds is not None, "call .fit() first"
        amp = self.result_ds["spatial_amplitude"].sel(component=component)
        phase = self.result_ds["spatial_phase"].sel(component=component)
        lat = self.result_ds["lat"].values
        lon = self.result_ds["lon"].values
        extent = [lon.min() - PAD, lon.max() + PAD, lat.min() - PAD, lat.max() + PAD]

        fig = plt.figure(figsize=(7, 10))
        ax1 = fig.add_subplot(2, 1, 1, projection=ccrs.PlateCarree())
        ax2 = fig.add_subplot(2, 1, 2, projection=ccrs.PlateCarree())

        for ax in (ax1, ax2):
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            ax.coastlines(resolution="10m", linewidth=0.8)
            ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
            gl.top_labels = False
            gl.right_labels = False

        im1 = ax1.pcolormesh(lon, lat, amp.values, cmap="viridis", shading="auto",
                              transform=ccrs.PlateCarree(), zorder=1)
        ax1.set_title(f"{self.name} - component {component} - amplitude", fontsize=10)
        fig.colorbar(im1, ax=ax1, orientation="horizontal", fraction=0.05, pad=0.08,
                     label="amplitude (a.u.)")

        im2 = ax2.pcolormesh(lon, lat, phase.values, cmap="twilight", vmin=-np.pi, vmax=np.pi,
                              shading="auto", transform=ccrs.PlateCarree(), zorder=1)
        ax2.set_title(f"{self.name} - component {component} - phase", fontsize=10)
        fig.colorbar(im2, ax=ax2, orientation="horizontal", fraction=0.05, pad=0.08,
                     label="phase (rad)")

        plt.tight_layout()
        self._finish(fig, save_path, f"comp{component}_amp_phase")

    def plot_temporal_component(self, component=0, ax=None, show_amplitude=True, save_path=None):
        """Real part of the (complex, Hilbert-domain) PC time series, plus
        (by default) its amplitude |PC(t)| as a second, separate line -
        NOT a mirrored +-envelope (that was our earlier, more confusing
        version - it drew the same amplitude twice, once positive and
        once negated, which looked "doubled"). Figs. 4-6 of Bueso et al.
        (2020) only plot Re(PC) in their "time series" panels; showing
        |PC(t)| alongside it here is an extra, clearly-labelled addition,
        not a paper convention. Set show_amplitude=False for the plain
        paper-style single line.
        """
        assert self.result_ds is not None, "call .fit() first"
        ds = self.result_ds
        t = ds[self.time_dim].values
        pc_real = ds["pc_real"].sel(component=component).values

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(9, 3))

        ax.plot(t, pc_real, color="#2166AC", linewidth=1.2, label="Re(PC)")
        if show_amplitude:
            pc_amp = ds["pc_amplitude"].sel(component=component).values
            ax.plot(t, pc_amp, color="#B2182B", linewidth=1.0, linestyle="--", label="|PC|")
            ax.legend(fontsize=8, loc="upper right")
        per = self.dominant_period(component)
        ax.set_title(f"{self.name} - PC {component} (temporal, period ~{per:.1f} months)", fontsize=10)
        ax.axhline(0, color="grey", linewidth=0.5)

        if created_fig:
            plt.tight_layout()
            self._finish(fig, save_path, f"comp{component}_temporal")

    def plot_kurtosis_diagnostics(self, show_surface=True, save_path=None):
        """Kurtosis-based hyperparameter selection diagnostics.

        rock.py (see rock.py, lines ~185-196) searches sigma and the number
        of rotated components (c) JOINTLY, as a 2D grid: kurtosis[s, r] for
        every (sigma, c) pair. It then picks:
            idx_optimal_sig = argmax( max(kurtosis, axis=1) )  # best-c per sigma, then best sigma
            idx_optimal_rot = argmax( max(kurtosis, axis=0) )  # best-sigma per c, then best c
        Those two `max(kurtosis, axis=...)` projections ARE, by construction,
        1D curves of kurtosis vs. sigma and vs. c - the same shape as Fig. 2
        in Bueso et al. (2020) ("Kernel sigma" / "Components c" panels).
        We recompute them here for plotting (cheap: our 2D array is already
        in memory, this is not a re-run of rock()). p, unlike sigma/c, was
        always optimized as its own separate 1D search in rock() (given the
        already-chosen sigma*/c*), so that panel is directly the paper's
        panel already - nothing to project there.

        Note: rock() does not (yet) return the actual array of sigma values
        tested (only n_sig, the count, plus the chosen optimal_sigma), so
        the sigma axis below is the search INDEX, not sigma x1e4 like the
        paper's x-axis - the shape/location of the peak is what matters for
        justifying the choice, the units on that one axis are the one thing
        we can't reproduce without an additional additive change to rock.py.
        """
        assert self.result_ds is not None, "call .fit() first"
        attrs = self.result_ds.attrs
        surf = self._kurtosis_sigma_rot  # shape (n_sig, n_rot-1)

        # ADDED (for plotting only, no change to how optimal_sig/optimal_rot
        # are actually chosen in rock() - same formulas, just kept as arrays
        # here instead of being collapsed straight to a single argmax index).
        # Curve over sigma: for each sigma, the best kurtosis over c
        surf_finite = np.where(np.isfinite(surf), surf, np.nan)
        kurtosis_vs_sigma = np.nanmax(surf_finite, axis=1)
        # Curve over c: for each c, the best kurtosis over the non-degenerate sigmas only
        usable = self._sigma_valid[:, None] & np.isfinite(surf)
        surf_usable = np.where(usable, surf, np.nan)
        kurtosis_vs_c = np.nanmax(surf_usable, axis=0)
        sigma_idx = self._sigmas
        c_values = np.arange(2, 2 + surf.shape[1])  # rotations = range(2, n_rot+1) in rock.py
        idx_optimal_sig = int(np.nanargmax(np.where(self._sigma_valid, kurtosis_vs_sigma, -np.inf)))
        idx_optimal_c = int(np.nanargmax(kurtosis_vs_c))

        n_cols = 4 if show_surface else 3
        fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 3.6))

        # Panel 1: Kernel sigma (paper-style 1D curve)
        axes[0].plot(sigma_idx, kurtosis_vs_sigma, marker="o", markersize=3, color="#1B9E77")
        axes[0].axvline(self._sigmas[idx_optimal_sig], color="#B2182B", linestyle="--",
                         label=f"chosen (idx={idx_optimal_sig})")
        bad = ~self._sigma_valid
        if bad.any():
            axes[0].axvspan(self._sigmas[bad].min(), self._sigmas[bad].max(),
                            color="grey", alpha=0.25, label="excluded (degenerate)")
        axes[0].set_xlabel("sigma")
        axes[0].set_ylabel("kurtosis")
        axes[0].set_title("Kernel sigma\n(max over c, per sigma)")
        axes[0].legend(fontsize=7)

        # Panel 2: Promax power p (already a native 1D search in rock())
        powers = np.arange(self.min_power, self.min_power + len(self._kurtosis_power))
        axes[1].plot(powers, self._kurtosis_power, marker="o", markersize=3, color="#D95F02")
        axes[1].axvline(attrs["optimal_pow"], color="#B2182B", linestyle="--",
                         label=f"chosen p={attrs['optimal_pow']}")
        axes[1].set_xlabel("Promax power p")
        axes[1].set_title("Power p")
        axes[1].legend(fontsize=7)

        # Panel 3: Components c (paper-style 1D curve)
        axes[2].plot(c_values, kurtosis_vs_c, marker="o", markersize=3, color="#7570B3")
        axes[2].axvline(c_values[idx_optimal_c], color="#B2182B", linestyle="--",
                         label=f"chosen c={c_values[idx_optimal_c]}")
        axes[2].set_xlabel("number of components c")
        axes[2].set_title("Components c\n(max over sigma, per c)")
        axes[2].legend(fontsize=7)

        # Panel 4 (extra, not in the paper): full joint (sigma, c) surface -
        # the two curves above are just row/column maxima of this surface.
        if show_surface:
            im = axes[3].imshow(np.where(self._sigma_valid[:, None], surf, np.nan), aspect="auto", cmap="viridis", origin="lower")
            axes[3].set_xlabel("rotation index (2..n_rot)")
            axes[3].set_ylabel("sigma index")
            axes[3].set_title("Extra: full (sigma, c)\njoint surface")
            fig.colorbar(im, ax=axes[3], fraction=0.046)

        fig.suptitle(f"{self.name} - hyperparameter selection diagnostics "
                     f"(chosen: sigma={attrs['optimal_sigma']:.3g}, "
                     f"c={attrs['optimal_rot']}, p={attrs['optimal_pow']})", fontsize=11)
        plt.tight_layout()
        self._finish(fig, save_path, "kurtosis")

    def plot_scree(self, ax=None, save_path=None):
        """Scree plot using explained_variance_pct (normalized to sum to
        100% across the retained components - see fit(); NOT a percentage
        of the total data variance, since components below the kurtosis
        threshold were already discarded before this point)."""
        assert self.result_ds is not None, "call .fit() first"
        pct = self.result_ds["explained_variance_pct"].values
        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(np.arange(len(pct)), pct, color="#4393C3")
        ax.set_xlabel("component")
        ax.set_ylabel("% varianza (normalizada, entre retenidas)")
        ax.set_title(f"{self.name} - scree plot")
        if created_fig:
            plt.tight_layout()
            self._finish(fig, save_path, "scree")


def compare_runs(run_a, run_b, n=6):
    """Match components of two runs (e.g. ERA5 vs CCI, same resolution).

    Returns two DataFrames (rows = components of run_a, cols = of run_b):
      - "amplitude_corr": Pearson correlation of the AMPLITUDE maps over
        the common valid pixels. Amplitude is used (not the real part)
        because the real part depends on each component's global phase,
        which is arbitrary - two identical modes can have unrelated real
        parts.
      - "pc_complex_corr": |<PC_a, PC_b>| / (|PC_a| |PC_b|), a phase-
        invariant correlation of the complex time series (only if both
        runs share the same time axis, i.e. same temporal resolution).
    """
    da, db = run_a.result_ds, run_b.result_ds
    assert da is not None and db is not None, "call .fit() on both runs first"
    na, nb = min(n, da.sizes["component"]), min(n, db.sizes["component"])
    amp_a, amp_b = da["spatial_amplitude"].values, db["spatial_amplitude"].values
    valid = ~np.isnan(amp_a[0]) & ~np.isnan(amp_b[0])
    # Correlation between the amplitude maps of every pair of components
    A = np.zeros((na, nb))
    for i in range(na):
        for j in range(nb):
            A[i, j] = np.corrcoef(amp_a[i][valid], amp_b[j][valid])[0, 1]
    row_names = []
    for i in range(na):
        row_names.append(f"{run_a.name} c{i}")
    column_names = []
    for j in range(nb):
        column_names.append(f"{run_b.name} c{j}")
    out = {"amplitude_corr": pd.DataFrame(A.round(2), index=row_names, columns=column_names)}
    ta, tb = da[run_a.time_dim].values, db[run_b.time_dim].values
    if len(ta) == len(tb):
        za = da["pc_real"].values + 1j * da["pc_imag"].values
        zb = db["pc_real"].values + 1j * db["pc_imag"].values
        za = za - za.mean(axis=1, keepdims=True)
        zb = zb - zb.mean(axis=1, keepdims=True)
        # Phase-independent correlation between the complex time series of every pair of components
        C = np.zeros((na, nb))
        for i in range(na):
            for j in range(nb):
                C[i, j] = abs(np.vdot(za[i], zb[j])) / (np.linalg.norm(za[i]) * np.linalg.norm(zb[j]))
        out["pc_complex_corr"] = pd.DataFrame(C.round(2), index=out["amplitude_corr"].index,
                                              columns=out["amplitude_corr"].columns)
    return out
