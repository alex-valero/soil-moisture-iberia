"""
Interpretation figures for ROCK-PCA on standardized monthly anomalies (zanom).

Generates in figures\\rock_pca\\06_interpretacion\\ :
  1. c3_vs_tendencia.png     -> CCI, component 3: does it match where soil moisture decreases?
  2. explica_c_d.png         -> an example pixel: where panels c and d of figure 1 come from
  3. nao_vs_componentes.png  -> NAO index against components 0-2 of ERA5-Land and CCI
  4. cci_c3_vs_trend.png     -> English 2 x 2 version of figure 1 for the thesis (std per decade)
and prints the key numbers (the same as in notas-interpretacion-2oct.md), plus the comparison of the
components of ERA5-Land and CCI used in the thesis (step "compare": correlations of maps and PCs, and the
trend contributed by each component).
Figure text and file names are output and are kept in Spanish so existing figures stay consistent.

Requires (they exist if make_anomalies.py and run_rockpca_anomalias.py have been run):
  Data\\SM\\processed\\aggregated\\monthly_anomalies\\{era5,cci}_monthly_zanom.nc
  Data\\SM\\processed\\rock_pca_results\\{era5,cci}_monthly_zanom_rockpca.nc
  Data\\SM\\processed\\masks\\iberia_mask.nc
  Data\\indices\\nao_cpc_mensual_2010_2024.txt   (only for figure 3)

It does not modify any data or results file: it only reads and saves the 3 figures.

---------------------------------------------------------------------------
KEY IDEA: "how much a component contributes to each pixel"
---------------------------------------------------------------------------
ROCK-PCA works with the complex series of each pixel (data + i * Hilbert transform).
With the c retained components, the series of each pixel j can be written as

    series_j(t) ≈ PC_0(t)*B_0j + PC_1(t)*B_1j + ... + PC_{c-1}(t)*B_{c-1,j}   (+ remainder)

where PC_k(t) is the complex time series of component k (the one in the .nc: pc_real + i*pc_imag)
and B_kj is one complex number per pixel. B is obtained by least squares (np.linalg.lstsq),
which is exact even if the rotated PCs are not perfectly orthogonal. |B| is practically
the amplitude map of the component (correlation 0.91-0.98 for C0-C3 of CCI).

The "part" of the real series of pixel j that corresponds to component k is the real part:
    part_kj(t) = Re( PC_k(t) * B_kj )
That part already includes the amplitude AND the phase of the pixel: if the phase is ~pi, the part
runs opposite to Re(PC_k). That is why the amplitude alone does not say where soil moisture decreases.

Trends: slope of the least-squares line (np.polyfit degree 1) in standard deviations per year
(the data are zanom). Significance: Kendall test (scipy.stats.kendalltau) WITHOUT autocorrelation
correction -> overestimates the significant pixels.
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from rock_pca.component_parts import (complex_pcs, component_part, load_zanom_and_rockpca,  # noqa: E402
                                      pixel_coefficients, values_to_map)
from rock_pca.plots_thesis import plot_component_vs_trend  # noqa: E402

# ---------------- settings ----------------
# c3_vs_tendencia, explica_c_d, nao_vs_componentes; "compare" only prints the ERA5-Land vs CCI numbers;
# "thesis" is the English 2 x 2 version of c3_vs_tendencia (cci_c3_vs_trend.png)
FIGURES_TO_MAKE = ["thesis", "compare", "c3", "pixel", "nao"]
NAO_PATH = config.INDICES_DIR / "nao_cpc_mensual_2010_2024.txt"
FIG_DIR = config.FIGURES_DIR / "rock_pca" / "06_interpretacion"
PRODUCT_LABELS = {"era5": "ERA5-Land", "cci": "CCI"}
NT = 180
T_YEARS = np.arange(NT) / 12.0           # time in years since Jan-2010
DECIMAL_YEAR = 2010 + T_YEARS            # for the time-series axes


# =============================== helper functions ===========================================
# (loading the zanom anomalies and the "part" of each component: see rock_pca/component_parts.py)
def slope(Y, t=T_YEARS):
    """Slope of the least-squares line of each column of Y (units/year)."""
    return np.polyfit(t, Y, 1)[0]


def draw_map(fig, ax, lon, lat, ok, v, title, cmap, vmin, vmax, label, points=None):
    """Simple map (no Cartopy): pixels + mask outline."""
    m = ax.pcolormesh(lon, lat, values_to_map(v, ok), cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
    ax.contour(lon, lat, ok.astype(float), levels=[0.5], colors="0.3", linewidths=0.6)
    if points is not None:
        LON, LAT = np.meshgrid(lon, lat)
        s = values_to_map(points.astype(float), ok) == 1
        ax.scatter(LON[s], LAT[s], s=1.2, c="k", lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_aspect(1 / np.cos(np.deg2rad(40)))
    ax.tick_params(labelsize=8)
    cb = fig.colorbar(m, ax=ax, shrink=0.85)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=8)


def save_figure(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = str(FIG_DIR / name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  figure saved:", path)


# =============================== figure 1: CCI C3 vs trend ==================================
def figure_c3_vs_trend(K=3):
    print(f"\n[1] CCI zanom, component {K} against the per-pixel trend")
    X, ok, lat, lon, res = load_zanom_and_rockpca("cci")
    PC = complex_pcs(res)
    B = pixel_coefficients(PC, X)
    S = res["spatial_amplitude"].values * np.exp(1j * res["spatial_phase"].values)
    Sk = S[K][ok]

    # reconstruction checks
    corr_BS = []                       # |B| against the amplitude map saved in the .nc, per component
    rec = 0                            # sum of the parts of all components (reconstruction)
    for k in range(PC.shape[1]):
        corr_BS.append(np.corrcoef(np.abs(B[k]), np.abs(S[k][ok]))[0, 1])
        rec = rec + component_part(PC, B, k)
    print("  corr |B| vs amplitude in the .nc per component:", np.round(corr_BS, 2))
    print(f"  variance of the data reproduced by the {PC.shape[1]} components: "
          f"{100 * (1 - ((X - rec) ** 2).sum() / (X ** 2).sum()):.1f} %")

    # (d) observed trend and (c) trend of the part of component K
    s_obs = slope(X)
    s_k = slope(component_part(PC, B, K))
    p_obs = np.zeros(X.shape[1])       # Kendall p-value of each pixel
    for i in range(X.shape[1]):
        p_obs[i] = st.kendalltau(T_YEARS, X[:, i]).pvalue
    print(f"  mean observed slope: {s_obs.mean():+.4f} std/year")
    for k in range(PC.shape[1]):
        sk = slope(component_part(PC, B, k))
        print(f"  C{k}: mean slope contributed {sk.mean():+.4f}; spatial corr with the observed one "
              f"{np.corrcoef(sk, s_obs)[0, 1]:+.2f}")
    print(f"  C{K}: corr(amplitude, observed trend) {np.corrcoef(np.abs(Sk), s_obs)[0, 1]:+.2f}; "
          f"corr(Re(pattern), observed trend) {np.corrcoef(Sk.real, s_obs)[0, 1]:+.2f}; "
          f"% pixels with |phase| > pi/2: {100 * np.mean(np.abs(np.angle(Sk)) > np.pi / 2):.0f}")

    # ERA5 (panel e): same observed trend, other product (independent of ROCK-PCA)
    Xe, oke, _, _, _ = load_zanom_and_rockpca("era5")
    assert np.array_equal(ok, oke), "ERA5 and CCI must have the same valid pixels"
    s_era = slope(Xe)
    p_era = np.zeros(Xe.shape[1])
    for i in range(Xe.shape[1]):
        p_era[i] = st.kendalltau(T_YEARS, Xe[:, i]).pvalue
    print(f"  % pixels with Kendall p<0.05: CCI {100 * np.mean(p_obs < 0.05):.0f}, "
          f"ERA5 {100 * np.mean(p_era < 0.05):.0f}; corr of CCI-ERA5 trend maps "
          f"{np.corrcoef(s_obs, s_era)[0, 1]:.2f}")

    # sensitivity: without 2010 (very wet year at the start of the series)
    sl = slice(12, NT)
    s_obs_b = slope(X[sl], T_YEARS[sl])
    s_k_b = slope(component_part(PC, B, K)[sl], T_YEARS[sl])
    s_era_b = slope(Xe[sl], T_YEARS[sl])
    LAT = np.broadcast_to(lat[:, None], ok.shape)[ok]
    print(f"  without 2010: spatial corr C{K} vs observed {np.corrcoef(s_k_b, s_obs_b)[0, 1]:.2f}")
    for name, m in (("N 40-44", LAT >= 40), ("centre 38.5-40", (LAT >= 38.5) & (LAT < 40)),
                    ("S 36-38.5", LAT < 38.5)):
        print(f"  {name:15s} CCI {s_obs[m].mean():+.4f} (without 2010 {s_obs_b[m].mean():+.4f}) | "
              f"ERA5 {s_era[m].mean():+.4f} (without 2010 {s_era_b[m].mean():+.4f}) | C{K} {s_k[m].mean():+.4f}")

    # ---- figure
    L = 0.12
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6), constrained_layout=True)
    amp = np.abs(Sk)
    draw_map(fig, ax[0, 0], lon, lat, ok, amp, f"(a) C{K} CCI: amplitud |S|", "Greens",
             0, np.nanpercentile(amp, 99), "amplitud")
    v = np.nanpercentile(np.abs(Sk.real), 99)
    draw_map(fig, ax[0, 1], lon, lat, ok, Sk.real, f"(b) C{K} CCI: Re(patron) = amplitud·cos(fase)",
             "RdBu_r", -v, v, f"Re(S)  (>0: sigue a Re(PC{K}))")
    draw_map(fig, ax[0, 2], lon, lat, ok, s_k, f"(c) Tendencia que aporta C{K} a cada pixel",
             "BrBG", -L, L, "desv. tipicas / año")
    draw_map(fig, ax[1, 0], lon, lat, ok, s_obs,
             "(d) Tendencia observada CCI zanom\n(puntos: Kendall p<0.05, sin corregir autocorr.)",
             "BrBG", -L, L, "desv. tipicas / año", points=p_obs < 0.05)
    draw_map(fig, ax[1, 1], lon, lat, ok, s_era,
             "(e) Tendencia observada ERA5-Land zanom\n(puntos: Kendall p<0.05)",
             "BrBG", -L, L, "desv. tipicas / año", points=p_era < 0.05)
    a = ax[1, 2]
    a.scatter(s_k, s_obs, s=6, c="#2a6f97", alpha=0.6, lw=0)
    a.axhline(0, c="0.7", lw=0.8)
    a.axvline(0, c="0.7", lw=0.8)
    a.set_xlabel(f"tendencia aportada por C{K} (c)", fontsize=9)
    a.set_ylabel("tendencia observada CCI (d)", fontsize=9)
    a.set_title(f"(f) Pixel a pixel: r = {np.corrcoef(s_k, s_obs)[0, 1]:.2f}\n"
                f"(con la amplitud sola, r = {np.corrcoef(amp, s_obs)[0, 1]:.2f})", fontsize=10)
    a.tick_params(labelsize=8)
    a.grid(alpha=0.3)
    fig.suptitle(f"CCI mensual zanom, componente {K}: ¿coincide con donde baja la humedad? "
                 "(tendencia lineal 2010-2024)", fontsize=12)
    save_figure(fig, "c3_vs_tendencia.png")


# =============================== figure 2: an example pixel =================================
def figure_explain_c_d(lat0=37.6, lon0=-5.0, K=3):
    print(f"\n[2] Example pixel (near {lat0}N, {lon0}E): where c and d come from")
    X, ok, lat, lon, res = load_zanom_and_rockpca("cci")
    PC = complex_pcs(res)
    B = pixel_coefficients(PC, X)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    la, lo = LAT[ok], LON[ok]
    j = int(np.argmin((la - lat0) ** 2 + (lo - lon0) ** 2))
    obs = X[:, j]
    tk = component_part(PC, B, K)[:, j]
    t0 = component_part(PC, B, 0)[:, j]
    for name, y in (("observed (d)", obs), (f"part C{K} (c)", tk), ("part C0", t0)):
        print(f"  slope {name:15s} {slope(y):+.4f} std/year")
    x0 = PC[:, 0].real
    r_all = st.linregress(T_YEARS, x0)
    r_no2010 = st.linregress(T_YEARS[12:], x0[12:])
    print(f"  Re(PC0) CCI: slope {r_all.slope:+.4f}/year (p={r_all.pvalue:.2f}); "
          f"without 2010 {r_no2010.slope:+.4f} (p={r_no2010.pvalue:.2f})")
    reg = X.mean(axis=1)
    g1, g2 = st.linregress(T_YEARS, reg), st.linregress(T_YEARS[12:], reg[12:])
    print(f"  CCI zanom regional mean: {g1.slope:+.4f}/year (p={g1.pvalue:.2f}); "
          f"without 2010 {g2.slope:+.4f} (p={g2.pvalue:.2f})")

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(4, 4)
    a = fig.add_subplot(gs[0, 3])
    a.pcolormesh(lon, lat, np.where(ok, 1.0, np.nan), cmap="Greys", vmin=0, vmax=3, shading="nearest")
    a.plot(lo[j], la[j], "o", ms=9, mfc="none", mec="crimson", mew=2)
    a.set_title("pixel del ejemplo", fontsize=9)
    a.set_aspect(1 / np.cos(np.deg2rad(40)))
    a.tick_params(labelsize=7)

    def row(r, y, title, color):
        a = fig.add_subplot(gs[r, :3])
        p = np.polyfit(T_YEARS, y, 1)
        a.plot(DECIMAL_YEAR, y, c=color, lw=1)
        a.plot(DECIMAL_YEAR, np.polyval(p, T_YEARS), c="k", lw=2, ls="--")
        a.axhline(0, c="0.7", lw=0.8)
        a.set_title(f"{title}   ->   pendiente de la recta = {p[0]:+.3f} desv. tipicas/año",
                    fontsize=10, loc="left")
        a.tick_params(labelsize=8)
        a.grid(alpha=0.3)

    row(0, obs, "(d) Serie OBSERVADA del pixel (CCI zanom)", "#2a6f97")
    row(1, tk, f"(c) Parte de esa serie que corresponde SOLO a la componente {K}", "#b5651d")
    row(2, t0, "Parte de esa serie que corresponde SOLO a la componente 0", "#6a4c93")
    a = fig.add_subplot(gs[3, :3])
    a.plot(DECIMAL_YEAR, x0, c="#6a4c93", lw=1, label="Re(PC0) CCI")
    a.plot(DECIMAL_YEAR, r_all.intercept + r_all.slope * T_YEARS, "k--", lw=2,
           label=f"recta 2010-2024: {r_all.slope:+.4f}/año (p={r_all.pvalue:.2f})")
    a.plot(DECIMAL_YEAR[12:], r_no2010.intercept + r_no2010.slope * T_YEARS[12:], c="crimson", ls=":", lw=2,
           label=f"recta sin 2010: {r_no2010.slope:+.4f}/año (p={r_no2010.pvalue:.2f})")
    a.axhline(0, c="0.7", lw=0.8)
    a.legend(fontsize=8, loc="lower left")
    a.grid(alpha=0.3)
    a.tick_params(labelsize=8)
    a.set_title("Serie temporal de la componente 0 (la de la figura overview): ¿tiene tendencia?",
                fontsize=10, loc="left")
    fig.suptitle(f"Como se calculan los paneles c y d, con un pixel (lat {la[j]:.2f}, lon {lo[j]:.2f})",
                 fontsize=12)
    save_figure(fig, "explica_c_d.png")


# =============================== figure 3: NAO against C0-C2 ================================
def read_nao():
    table = np.loadtxt(NAO_PATH, comments="#")
    assert table.shape == (15, 13) and table[0, 0] == 2010 and table[-1, 0] == 2024, \
        "the NAO file must have 15 rows (2010-2024) x (year + 12 months)"
    return table[:, 1:].ravel()


def figure_nao(months=(12, 1, 2, 3, 4), n_comp=3):
    """Correlation between the NAO (3-month moving average: the soil integrates the rain of several
    months) and soil moisture, only in the months `months` (response to the winter NAO)."""
    print("\n[3] NAO against the zanom components")
    nao = read_nao()
    nao3 = np.convolve(nao, np.ones(3) / 3, mode="full")[:NT]
    nao3[:2] = np.nan                         # the first 2 months do not have 3 previous months
    month = np.tile(np.arange(1, 13), 15)
    sel = np.isin(month, months) & np.isfinite(nao3)

    fig, ax = plt.subplots(2, n_comp + 1, figsize=(19, 8), constrained_layout=True)
    for i, prod in enumerate(("era5", "cci")):
        X, ok, lat, lon, res = load_zanom_and_rockpca(prod)
        label = PRODUCT_LABELS[prod]
        # NAO-soil moisture correlation map, pixel by pixel
        cm = np.zeros(X.shape[1])
        for p in range(X.shape[1]):
            cm[p] = np.corrcoef(nao3[sel], X[sel, p])[0, 1]
        print(f"  {label}: regional mean vs NAO r = {np.corrcoef(nao3[sel], X[sel].mean(1))[0, 1]:+.2f}; "
              f"NAO map: min {cm.min():+.2f}, mean {cm.mean():+.2f}")
        draw_map(fig, ax[i, 0], lon, lat, ok, cm, f"{label}: corr(NAO 3 meses, humedad)\nmeses dic-abr",
                 "RdBu", -0.6, 0.6, "r")
        for k in range(n_comp):
            sp = res["spatial_pattern"].values[k][ok]
            r_spatial = np.corrcoef(cm, sp)[0, 1]
            r_temporal = np.corrcoef(nao3[sel], res["pc_real"].values[k][sel])[0, 1]
            print(f"    C{k}: temporal corr Re(PC) vs NAO {r_temporal:+.2f}; "
                  f"spatial corr NAO map vs Re(pattern) {r_spatial:+.2f}")
            v = np.nanpercentile(np.abs(sp), 99)
            draw_map(fig, ax[i, k + 1], lon, lat, ok, sp,
                     f"{label} C{k}: Re(patron)\ncorr espacial con mapa NAO: {r_spatial:+.2f}",
                     "RdBu_r", -v, v, "Re(S)")
    fig.suptitle("Indice NAO (NOAA CPC, media movil de 3 meses) frente a las componentes zanom. "
                 "Mapa NAO: rojo = con NAO+ el suelo esta mas seco. Patrones: mismos colores que las "
                 "figuras overview (rojo = Re(S)>0)", fontsize=11)
    save_figure(fig, "nao_vs_componentes.png")


# =============================== numbers: ERA5-Land against CCI ============================
def print_product_comparison():
    """Prints (no figure):
    - the correlation between every ERA5-Land component and every CCI component: spatial
      (amplitude map and real pattern, over the 1000 pixels) and temporal (real part of the PCs);
    - for each component of each product, the spatial correlation between the trend it contributes
      to each pixel and the observed trend of that pixel (the same calculation as panel f of
      figure 1, done for every component, so that the two products can be compared)."""
    print("\n[4] ERA5-Land against CCI (zanom components)")
    Xe, oke, _, _, res_era = load_zanom_and_rockpca("era5")
    Xc, okc, _, _, res_cci = load_zanom_and_rockpca("cci")
    assert np.array_equal(oke, okc), "ERA5 and CCI must have the same valid pixels"
    for name, res in (("ERA5-Land", res_era), ("CCI", res_cci)):
        print(f"  {name}: explained variance (%) {np.round(res['explained_variance_pct'].values, 1)}")

    measures = (("amplitude map", "spatial_amplitude"), ("Re(pattern)", "spatial_pattern"),
                ("Re(PC)", "pc_real"))
    for label, var in measures:
        print(f"  correlation of {label}: rows ERA5-Land C0..C{res_era.sizes['component'] - 1}, "
              f"columns CCI C0..C{res_cci.sizes['component'] - 1}")
        for i in range(res_era.sizes["component"]):
            values_era = res_era[var].values[i]
            row_values = []
            for j in range(res_cci.sizes["component"]):
                values_cci = res_cci[var].values[j]
                if var != "pc_real":                # spatial maps: only the valid pixels
                    r = np.corrcoef(values_era[oke], values_cci[okc])[0, 1]
                else:
                    r = np.corrcoef(values_era, values_cci)[0, 1]
                row_values.append(f"{r:+.2f}")
            print(f"    ERA5 C{i}: " + "  ".join(row_values))

    for name, X, res in (("ERA5-Land", Xe, res_era), ("CCI", Xc, res_cci)):
        PC = complex_pcs(res)
        B = pixel_coefficients(PC, X)
        s_obs = slope(X)
        print(f"  {name}: spatial corr between the trend each component contributes and the observed trend, "
              "and least-squares slope of the observed trend against that contribution (pixel by pixel)")
        for k in range(PC.shape[1]):
            s_k = slope(component_part(PC, B, k))
            print(f"    C{k}: r {np.corrcoef(s_k, s_obs)[0, 1]:+.2f}; slope {np.polyfit(s_k, s_obs, 1)[0]:+.2f}")

        # C0: share of the pixels in phase with the component (|spatial phase| < pi/2)
        phase0 = res["spatial_phase"].values[0][oke]
        print(f"  {name} C0: {100 * np.mean(np.abs(phase0) < np.pi / 2):.0f} % of the pixels with |phase| < pi/2")
        # C0: linear slope of its time series, with and without 2010 (per decade, arbitrary units)
        pc0 = res["pc_real"].values[0]
        slope_all = 10 * np.polyfit(T_YEARS, pc0, 1)[0]
        slope_no2010 = 10 * np.polyfit(T_YEARS[12:], pc0[12:], 1)[0]
        print(f"  {name} C0: slope of Re(PC0) per decade {slope_all:+.4f}; without 2010 {slope_no2010:+.4f}")


# =============================== figure for the thesis: CCI C3 vs trend (English) ==========
def figure_c3_vs_trend_thesis(K=3):
    """English 2 x 2 version of figure 1 for the thesis (rock_pca/plots_thesis.py), with the slopes in
    standard deviations per decade. Least-squares slopes, as in figure 1: being linear, the slopes
    contributed by all the components add up to the slope of the reconstructed series, which is what
    allows speaking of 'the trend contributed by C3'."""
    print(f"\n[5] Thesis figure: CCI zanom C{K} against the per-pixel trend")
    X, ok, lat, lon, res = load_zanom_and_rockpca("cci")
    PC = complex_pcs(res)
    B = pixel_coefficients(PC, X)
    slope_observed = 10 * slope(X)                               # std per decade
    slope_component = 10 * slope(component_part(PC, B, K))
    time = res["time"].values
    plot_component_vs_trend(lat, lon, ok, slope_component, slope_observed, time, res["pc_real"].values[K], K,
                            res["explained_variance_pct"].values[K], "CCI", "std / decade",
                            f"CCI standardised anomalies, component {K} against the linear trend of each pixel, "
                            "2010–2024", FIG_DIR / "cci_c3_vs_trend.png", show_title=False)   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
    print(f"  r = {np.corrcoef(slope_component, slope_observed)[0, 1]:.2f}")


# ---------------- steps ----------------
if "thesis" in FIGURES_TO_MAKE:
    figure_c3_vs_trend_thesis()
if "compare" in FIGURES_TO_MAKE:
    print_product_comparison()
if "c3" in FIGURES_TO_MAKE:
    figure_c3_vs_trend()
if "pixel" in FIGURES_TO_MAKE:
    figure_explain_c_d()
if "nao" in FIGURES_TO_MAKE:
    figure_nao()
