"""
Mask of the Iberian Peninsula + Balearic Islands on the CCI 0.25 deg grid.

Reason: the common mask (masks/valid_data_fraction.nc, variable
common_mask_full, n=1173) was built on the bounding box
35.8-43.9 N / -9.6-4.4 E, which also includes pixels of France (110),
Algeria (62) and Morocco (1). Here each valid pixel is assigned to the
country covering the largest area of its 0.25 deg cell (Natural Earth 10m,
admin-0) and only Spain, Portugal, Andorra and Gibraltar are kept.
Expected result: n = 1000 (Spain 850 + Portugal 150).

Output: masks/iberia_mask.nc with
  - iberia_mask (lat, lon): 1 = valid pixel of the common mask AND in
    Spain/Portugal/Andorra/Gibraltar; NaN elsewhere.
  - country (lat, lon): name of the country assigned to each valid pixel.

Usage:  python python_scripts/03_masks_aggregation/make_iberia_mask.py
Optional: --geojson path/ne_10m_admin_0_countries.geojson to avoid the
cartopy download (same Natural Earth data).
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from shapely.geometry import box, shape
from shapely.strtree import STRtree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

BASE = config.PROCESSED
KEEP = {"Spain", "Portugal", "Andorra", "Gibraltar"}
HALF = 0.125  # half cell size (deg)


def load_countries(geojson=None):
    if geojson:
        import json
        gj = json.load(open(geojson, encoding="utf-8"))
        return ([shape(f["geometry"]) for f in gj["features"]],
                [f["properties"]["ADMIN"] for f in gj["features"]])
    import cartopy.io.shapereader as shpreader
    path = shpreader.natural_earth(resolution="10m", category="cultural",
                                   name="admin_0_countries")
    recs = list(shpreader.Reader(path).records())
    return [r.geometry for r in recs], [r.attributes["ADMIN"] for r in recs]


def build(base: Path, geojson=None) -> xr.Dataset:
    m = xr.open_dataset(base / "masks" / "valid_data_fraction.nc")
    common = m["common_mask_full"].values == 1
    lat = m["lat"].values.astype(float)
    lon = m["lon"].values.astype(float)

    geoms, names = load_countries(geojson)
    tree = STRtree(geoms)
    country = np.full(common.shape, "", dtype=object)
    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            if not common[i, j]:
                continue
            cell = box(lo - HALF, la - HALF, lo + HALF, la + HALF)
            best, best_a = "", 0.0
            for k in tree.query(cell):
                a = geoms[k].intersection(cell).area
                if a > best_a:
                    best, best_a = names[k], a
            if best == "":  # coastal cell with no land polygon inside
                best = names[tree.nearest(cell)]
            country[i, j] = best

    keep = common & np.isin(country, list(KEEP))
    ds = xr.Dataset(
        {
            "iberia_mask": (("lat", "lon"), np.where(keep, 1.0, np.nan)),
            "country": (("lat", "lon"), country.astype(str)),
        },
        coords={"lat": m["lat"], "lon": m["lon"]},
        attrs={
            "description": "Common valid-pixel mask restricted to the Iberian "
                           "Peninsula + Balearics (Spain, Portugal, Andorra, Gibraltar).",
            "method": "each valid 0.25 deg cell assigned to the admin-0 country "
                      "covering the largest area of the cell (Natural Earth 10m)",
            "source_mask": "valid_data_fraction.nc:common_mask_full",
            "n_valid_common": int(common.sum()),
            "n_valid_iberia": int(keep.sum()),
        },
    )
    return ds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--geojson", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = Path(a.base)
    ds = build(base, a.geojson)
    vals, counts = np.unique(ds["country"].values[ds["country"].values != ""],
                             return_counts=True)
    for v, c in zip(vals, counts):
        print(f"{v:12s} {c}")
    print("n iberia =", ds.attrs["n_valid_iberia"])
    out = Path(a.out) if a.out else base / "masks" / "iberia_mask.nc"
    ds.to_netcdf(out)
    print("saved:", out)
