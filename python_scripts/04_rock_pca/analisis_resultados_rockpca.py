"""
Exploratory analysis of the ROCK-PCA results and of the trends (30 Sept 2026).

It makes 3 figures in figures/analisis/ and prints a short summary
(figure text and file names are kept in Spanish):
  fig1_tendencias.png  mean Iberia anomaly (ERA5-Land vs CCI) + maps of the Sen trend of the annual
                       mean (dots: Mann-Kendall p<0.05 WITHOUT correction for autocorrelation or
                       multiple tests -> indicative only)
  fig2_modo_anual.png  annual mode of ROCK-PCA (component 0 of the original monthly series): relative
                       amplitude, lag in days (phase/2pi*365; + = peak earlier than the mean) and
                       annual intensity of the cycle (mean |PC0| of each year)
  fig3_regiones.png    annual mean per region (South / Centre / North-NW)

It is exploratory, not a formal trend test: n = 15 years, no autocorrelation correction.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\04_rock_pca\\analisis_resultados_rockpca.py
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy import stats

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# ---------------- settings ----------------
OUT_DIR = config.FIGURES_DIR / "analisis"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
MUTED = "#8a8a85"
SLOPE_LIMIT = 0.03          # colour limit of the trend maps (m3/m3 per decade)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})


# ---------------- helper functions ----------------
def iberia_mean(values, weights):
    """Mean over the mask of each month of a (time, lat, lon) array, weighted by cos(latitude)."""
    return np.nansum(values * weights, axis=(1, 2)) / weights.sum()


def remove_monthly_climatology(series, n_years):
    """Subtract from a monthly series the mean of each calendar month."""
    climatology = np.zeros(12)
    for month in range(12):
        climatology[month] = series[month::12].mean()
    return series - np.tile(climatology, n_years)


def annual_means(values, n_years):
    """From (time, lat, lon) monthly values to (year, lat, lon) annual means."""
    return values.reshape(n_years, 12, values.shape[1], values.shape[2]).mean(axis=1)


def sen_slope_and_kendall_maps(values, mask, years, n_years):
    """Maps of the Theil-Sen slope (per decade) and Kendall p-value of the annual mean of each pixel."""
    annual = annual_means(values, n_years)
    slope = np.full(values.shape[1:], np.nan)
    p_value = np.full(values.shape[1:], np.nan)
    rows, columns = np.where(mask)
    for i, j in zip(rows, columns):
        slope[i, j] = stats.theilslopes(annual[:, i, j], years)[0] * 10
        p_value[i, j] = stats.kendalltau(years, annual[:, i, j])[1]
    return slope, p_value


def pettitt_test(series, years):
    """Pettitt change-point test: year after which the series changes most, and its approximate p-value."""
    n = len(series)
    statistic = []
    for k in range(n - 1):
        total = 0
        for t in range(k + 1):
            for j in range(k + 1, n):
                total = total + np.sign(series[t] - series[j])
        statistic.append(total)
    largest = np.max(np.abs(statistic))
    change = int(np.argmax(np.abs(statistic)))
    p_value = min(1.0, 2 * np.exp(-6 * largest ** 2 / (n ** 3 + n ** 2)))
    return years[change], p_value


def add_map(fig, position, title):
    """New map panel of Iberia with coastlines and borders."""
    ax = fig.add_subplot(position, projection=ccrs.PlateCarree())
    ax.set_extent([-10, 4.6, 35.8, 44.2])
    ax.coastlines(lw=.5, color="#555")
    ax.add_feature(cfeature.BORDERS, lw=.4, ls=":", edgecolor="#555")
    ax.set_title(title, fontsize=9)
    return ax


def hide_top_right(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------- data ----------------
os.makedirs(OUT_DIR, exist_ok=True)
mask_file = xr.open_dataset(config.IBERIA_MASK)
mask = mask_file.iberia_mask.values == 1
lat = mask_file.lat.values
lon = mask_file.lon.values
grid_lat, grid_lon = np.meshgrid(lat, lon, indexing="ij")
era5 = xr.open_dataset(config.MONTHLY_DIR / "era5_monthly.nc").swvl1_daily_mean.values
cci = xr.open_dataset(config.MONTHLY_DIR / "cci_monthly.nc").sm.values
n_years = era5.shape[0] // 12
years = np.arange(2010, 2010 + n_years)
weights = np.where(mask, np.cos(np.deg2rad(lat))[:, None], 0.0)    # cos(lat) inside the mask, 0 outside

# ---------------- numeric summary ----------------
anomaly_era5 = remove_monthly_climatology(iberia_mean(era5, weights), n_years)
anomaly_cci = remove_monthly_climatology(iberia_mean(cci, weights), n_years)
print("ERA5-CCI correlation of the mean monthly Iberia anomaly:",
      round(np.corrcoef(anomaly_era5, anomaly_cci)[0, 1], 3))

trend_maps = {}
for name, values in [("ERA5-Land", era5), ("CCI", cci)]:
    slope, p_value = sen_slope_and_kendall_maps(values, mask, years, n_years)
    trend_maps[name] = (slope, p_value)
    significant = p_value[mask] < 0.05
    print(f"{name}: median Sen slope {np.nanmedian(slope):+.4f} m3/m3/decade; "
          f"pixels with MK p<0.05: {np.mean(significant) * 100:.0f}% "
          f"(negative {np.mean(significant & (slope[mask] < 0)) * 100:.0f}%)")
print("Spatial correlation of the ERA5 vs CCI trend maps:",
      round(np.corrcoef(trend_maps["ERA5-Land"][0][mask], trend_maps["CCI"][0][mask])[0, 1], 2))

regions = {
    "Sur (lat < 39N)": (grid_lat < 39) & mask,
    "Centro (39-41.5N)": (grid_lat >= 39) & (grid_lat <= 41.5) & mask,
    "Norte-NW (>41.5N, oeste de 3W)": (grid_lat > 41.5) & (grid_lon < -3) & mask,
}
for name, values in [("ERA5-Land", era5), ("CCI", cci)]:
    annual = annual_means(values, n_years)
    for region, region_mask in regions.items():
        series = annual[:, region_mask].mean(axis=1)
        change_year, change_p = pettitt_test(series, years)
        print(f"  {name:9s} {region:32s} Sen {stats.theilslopes(series, years)[0] * 10:+.4f}/dec "
              f"(MK p={stats.kendalltau(years, series)[1]:.3f}); Pettitt: change after {change_year} "
              f"(p={change_p:.2f}); 2016-24 minus 2010-14: {series[6:].mean() - series[:5].mean():+.4f}")

# ---------------- figure 1: mean anomaly and trend maps ----------------
fig = plt.figure(figsize=(12, 7.2))
ax = fig.add_subplot(2, 1, 1)
time_axis = years[0] + np.arange(len(anomaly_era5)) / 12 + 1 / 24
for series, color, name in [(anomaly_era5, BLUE, "ERA5-Land"), (anomaly_cci, ORANGE, "ESA CCI SM")]:
    ax.plot(time_axis, series, color=color, lw=.8, alpha=.35)
    moving_mean = np.convolve(series, np.ones(12) / 12, mode="valid")      # 12-month moving average
    ax.plot(time_axis[6:-5], moving_mean, color=color, lw=2, label=f"{name} (media movil 12 meses)")
ax.axvspan(2014, 2017, color="#bbbbbb", alpha=.25, lw=0)
ax.axhline(0, color=MUTED, lw=.6)
ax.set_ylabel("anomalia de humedad (m3/m3)")
ax.set_xlim(years[0], years[-1] + 1)
ax.set_title("Media Iberia (ponderada por cos lat): anomalia respecto a la climatologia mensual",
             fontsize=10, loc="left")
ax.legend(frameon=False, loc="lower left", fontsize=8)
hide_top_right(ax)
for position, name in [(223, "ERA5-Land"), (224, "CCI")]:
    slope, p_value = trend_maps[name]
    map_ax = add_map(fig, position, f"{name}: tendencia Sen de la media anual (m3/m3 por decada)\n"
                                    "puntos: Mann-Kendall p<0.05 sin corregir (orientativo)")
    image = map_ax.pcolormesh(lon, lat, np.where(mask, slope, np.nan), cmap="BrBG", vmin=-SLOPE_LIMIT,
                              vmax=SLOPE_LIMIT, transform=ccrs.PlateCarree())
    dot_rows, dot_columns = np.where(mask & (p_value < 0.05))
    map_ax.scatter(lon[dot_columns], lat[dot_rows], s=1.5, c="k", transform=ccrs.PlateCarree())
    plt.colorbar(image, ax=map_ax, fraction=.035, pad=.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_tendencias.png", dpi=170)
plt.close(fig)

# ---------------- figure 2: annual mode of ROCK-PCA ----------------
fig = plt.figure(figsize=(12, 6.4))
runs = [("era5_monthly_rockpca.nc", "ERA5-Land", BLUE, [231, 232, 233]),
        ("cci_monthly_rockpca.nc", "ESA CCI SM", ORANGE, [234, 235, 236])]
for file_name, name, color, positions in runs:
    result = xr.open_dataset(config.ROCKPCA_RESULTS_DIR / file_name)
    amplitude = result.spatial_amplitude[0].values
    phase = result.spatial_phase[0].values

    map_ax = add_map(fig, positions[0], f"{name} - modo anual ({result.explained_variance_pct.values[0]:.0f}%)\n"
                                        "amplitud relativa (1 = media Iberia)")
    image = map_ax.pcolormesh(lon, lat, amplitude / np.nanmean(amplitude), cmap="viridis", vmin=.3, vmax=1.7,
                              transform=ccrs.PlateCarree())
    plt.colorbar(image, ax=map_ax, fraction=.035, pad=.02)

    map_ax = add_map(fig, positions[1], f"{name} - modo anual: desfase (dias)\n+ = el pico llega antes que la media")
    image = map_ax.pcolormesh(lon, lat, phase / (2 * np.pi) * 365, cmap="RdBu_r", vmin=-25, vmax=25,
                              transform=ccrs.PlateCarree())
    plt.colorbar(image, ax=map_ax, fraction=.035, pad=.02)

    ax = fig.add_subplot(positions[2])
    pc0 = result.pc_real[0].values + 1j * result.pc_imag[0].values
    yearly_intensity = np.abs(pc0).reshape(n_years, 12).mean(axis=1)
    ax.bar(years, yearly_intensity / yearly_intensity.mean(), color=color, width=.7)
    ax.axhline(1, color=MUTED, lw=.6)
    ax.set_ylim(.7, 1.2)
    ax.set_xticks(range(years[0], years[-1] + 1, 2))
    ax.set_title(f"{name}: intensidad del ciclo estacional por año\n(|PC0| medio del año / media)", fontsize=9)
    hide_top_right(ax)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_modo_anual.png", dpi=170)
plt.close(fig)

# ---------------- figure 3: annual mean per region ----------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
region_names = list(regions)
for r in range(len(region_names)):
    ax = axes[r]
    region_mask = regions[region_names[r]]
    for values, color, name in [(era5, BLUE, "ERA5-Land"), (cci, ORANGE, "ESA CCI SM")]:
        series = annual_means(values, n_years)[:, region_mask].mean(axis=1)
        series = series - series.mean()
        ax.plot(years, series, "-o", color=color, lw=2, ms=4, label=name)
        # dashed lines: mean of 2010-14 and of 2016-24
        ax.hlines([series[:5].mean(), series[6:].mean()], [2010, 2016], [2014, 2024], color=color, lw=1, ls="--")
    ax.axvspan(2014, 2016, color="#bbbbbb", alpha=.25, lw=0)
    ax.axhline(0, color=MUTED, lw=.6)
    ax.set_title(f"{region_names[r]} (n={region_mask.sum()})", fontsize=9, loc="left")
    ax.set_xticks(range(2010, 2025, 2))
    hide_top_right(ax)
axes[0].set_ylabel("anomalia media anual (m3/m3)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle("Media anual por region (anomalia respecto a 2010-2024); discontinuas = media 2010-14 y 2016-24",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_regiones.png", dpi=170)
plt.close(fig)
print("Figures saved in", OUT_DIR)
