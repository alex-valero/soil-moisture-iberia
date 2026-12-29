"""
How much each ROCK-PCA component contributes to the series of each pixel.

ROCK-PCA works with the complex series of each pixel (data + i * Hilbert transform). With the c
retained components, the series of pixel j can be written as

    series_j(t) ≈ PC_0(t)*B_0j + PC_1(t)*B_1j + ... + PC_{c-1}(t)*B_{c-1,j}   (+ remainder)

where PC_k(t) is the complex time series of component k (pc_real + i*pc_imag in the results file)
and B_kj is one complex number per pixel, obtained by least squares (np.linalg.lstsq).

The "part" of the real series of pixel j that corresponds to component k is the real part
    part_kj(t) = Re( PC_k(t) * B_kj )
It already includes the amplitude AND the phase of the pixel (with a phase of ~pi the part runs
opposite to Re(PC_k)).

Used by 04_rock_pca/interpretacion_zanom.py and 05_stl/plot_stl_slopes.py, with the ROCK-PCA of
the monthly zanom anomalies.
"""
import numpy as np
import xarray as xr
from scipy.signal import hilbert

import config

ZANOM_VARIABLES = {"era5": "swvl1_daily_mean", "cci": "sm"}


def load_zanom_and_rockpca(product):
    """
    Returns (anomalies, valid, lat, lon, result) for 'era5' or 'cci':
      anomalies : zanom anomalies as (time, valid pixel), each pixel centred in time as in rock()
      valid     : (lat, lon) True/False map of the pixels used
      result    : Dataset with the ROCK-PCA results of zanom for that product
    """
    path = config.ANOM_DIR / f"{product}_monthly_zanom.nc"
    da = xr.open_dataset(path)[ZANOM_VARIABLES[product]]
    da = da.transpose(da.dims[0], "lat", "lon")
    mask = xr.open_dataset(config.IBERIA_MASK)["iberia_mask"].values
    values = da.where(mask[None] == 1).values.astype(float)
    valid = ~np.isnan(values[0])
    anomalies = values[:, valid]
    anomalies = anomalies - anomalies.mean(axis=0)
    result = xr.open_dataset(config.ROCKPCA_RESULTS_DIR / f"{product}_monthly_zanom_rockpca.nc")
    return anomalies, valid, da["lat"].values, da["lon"].values, result


def complex_pcs(result):
    """Complex time series of the components, as (time, component)."""
    return (result["pc_real"].values + 1j * result["pc_imag"].values).T


def pixel_coefficients(pcs, anomalies):
    """
    B (component, pixel) such that hilbert(anomalies) ≈ pcs @ B, by least squares.
    The anomalies are made complex as in rock(): Hilbert transform in time, then centred again.
    """
    complex_anomalies = hilbert(anomalies, axis=0)
    complex_anomalies = complex_anomalies - complex_anomalies.mean(axis=0)
    return np.linalg.lstsq(pcs, complex_anomalies, rcond=None)[0]


def component_part(pcs, coefficients, k):
    """Real part of each pixel's series that comes from component k only: (time, pixel)."""
    return (pcs[:, k][:, None] * coefficients[k][None, :]).real


def values_to_map(values, valid):
    """Put one value per valid pixel back on the (lat, lon) grid, with NaN elsewhere."""
    grid = np.full(valid.shape, np.nan)
    grid[valid] = values
    return grid
