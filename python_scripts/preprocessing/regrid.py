"""
Conservative (area-weighted) regridding between two regular lat/lon grids, from a finer grid to a
coarser one (for example ERA5-Land 0.1 deg -> CCI 0.25 deg).

Both grids are regular lat/lon grids, so the 2D conservative regrid (as done by xESMF/ESMF/CDO) is
separable into two independent 1D problems: one along latitude, one along longitude. This avoids
depending on ESMF/xESMF, which is very hard to install on Windows.

Moved here on 4-nov-2026 from 02_preprocessing/regrid_era5land_to_cci.py (unchanged), so that other
scripts (08_climate/) can use the same regridding.
"""
import numpy as np
import xarray as xr


def cell_edges(centers: np.ndarray) -> np.ndarray:
    """
    Compute cell edges for a regular (uniformly spaced) 1D coordinate axis,
    given the cell centers. Works for either ascending or descending order.

    For n centers, returns n+1 edges: edges[i], edges[i+1] bound centers[i].
    Interior edges are midpoints between consecutive centers; the two outer
    edges are extrapolated assuming the same spacing as the nearest interior
    gap (valid for a uniform grid).
    """
    centers = np.asarray(centers, dtype=np.float64)
    mids = (centers[:-1] + centers[1:]) / 2.0
    first_edge = centers[0] - (mids[0] - centers[0])
    last_edge = centers[-1] + (centers[-1] - mids[-1])
    return np.concatenate([[first_edge], mids, [last_edge]])


def overlap_weights_1d(src_centers: np.ndarray, tgt_centers: np.ndarray) -> np.ndarray:
    """
    Build a (n_src, n_tgt) weight matrix for 1D conservative (area-weighted)
    regridding from a source axis to a target axis, both regular grids.

    weights[y, j] = fraction of source cell y's overlap with target cell j,
    normalized so that each column j sums to 1 (i.e. weights[:, j] is a
    proper weighted-average operator over the source cells that fall inside
    target cell j). If the source domain only partially covers a target
    cell (edge effect), the normalization is still exact over the covered
    fraction - this avoids biasing boundary cells.
    """
    src_edges = cell_edges(src_centers)
    tgt_edges = cell_edges(tgt_centers)

    n_src = len(src_centers)
    n_tgt = len(tgt_centers)
    weights = np.zeros((n_src, n_tgt), dtype=np.float64)

    for y in range(n_src):
        src_lo, src_hi = sorted((src_edges[y], src_edges[y + 1]))
        for j in range(n_tgt):
            tgt_lo, tgt_hi = sorted((tgt_edges[j], tgt_edges[j + 1]))
            overlap = min(src_hi, tgt_hi) - max(src_lo, tgt_lo)
            if overlap > 0:
                weights[y, j] = overlap

    # Normalize each target column to sum to 1 over the covered fraction.
    col_sums = weights.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = np.nan  # avoid div-by-zero for fully uncovered columns
    weights = weights / col_sums
    return weights


def conservative_regrid(
    da: xr.DataArray,
    lat_weights: np.ndarray,
    lon_weights: np.ndarray,
    lat_dim: str,
    lon_dim: str,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
    tgt_lat_name: str,
    tgt_lon_name: str,
) -> xr.DataArray:
    """
    Apply separable conservative regridding to a DataArray with dims
    (..., lat_dim, lon_dim), NaN-aware (missing source cells are excluded
    from the weighted average rather than poisoning it).

    This stays lazy if `da` is dask-backed: nothing is actually computed
    here, it just builds the computation graph. The real work happens when
    something downstream (e.g. to_netcdf) triggers .compute().
    """
    valid = da.notnull()
    filled = da.fillna(0.0)

    W_lat = xr.DataArray(lat_weights, dims=[lat_dim, tgt_lat_name],
                          coords={lat_dim: da[lat_dim].values, tgt_lat_name: tgt_lat})
    W_lon = xr.DataArray(lon_weights, dims=[lon_dim, tgt_lon_name],
                          coords={lon_dim: da[lon_dim].values, tgt_lon_name: tgt_lon})

    # Step 1: reduce latitude axis (numerator and denominator separately)
    num1 = xr.dot(filled, W_lat, dims=lat_dim)
    den1 = xr.dot(valid.astype(np.float64), W_lat, dims=lat_dim)

    # Step 2: reduce longitude axis
    num2 = xr.dot(num1, W_lon, dims=lon_dim)
    den2 = xr.dot(den1, W_lon, dims=lon_dim)

    result = num2 / den2
    result = result.where(den2 > 0)  # NaN where a target cell had no valid source data at all
    return result
