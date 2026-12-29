"""
Brief comparison of the precipitation of E-OBS (stations) and ERA5-Land (reanalysis), 2010-2024.

Why: E-OBS is independent of the soil moisture products but, in the public ECA&D lists, mainland
Portugal has very few precipitation stations from 2011 on, and the ensemble spread of E-OBS in
Portugal jumps from 2010 to 2011 (relative to the precipitation: 0.47 -> 0.72; Spain stays near
0.45). ERA5-Land precipitation comes from the model, so it does not depend on the station network: if
E-OBS changes in Portugal from 2010 to 2011 and ERA5-Land does not, the change comes from the network.

Pixels compared: those of the Iberia mask with data in both products every month (E-OBS has no data
in 19 coastal and island pixels). Spain and Portugal from the country of each pixel in the mask
(Andorra and Gibraltar left out of the two regions). Regional means are simple means over the pixels.
ERA5-Land "months" may be shifted by one day (see download_era5land_precip.py).

Output (only figures; numbers are printed):
    figures\\climate\\precipitation\\annual_eobs_vs_era5land.png
    figures\\climate\\precipitation\\mean_annual_maps_eobs_vs_era5land.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\03_eobs_checks\\compare_precipitation.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate import plots_eobs_checks  # noqa: E402
from climate.precipitation import (annual_totals, common_pixels, monthly_totals_from_daily,  # noqa: E402
                                   ratio_by_year, regional_mean)

# ---------------- settings ----------------
EOBS_PATH = config.CLIMATE_PROCESSED / "eobs_rr_daily_2010_2024.nc"
ERA5_PATH = config.CLIMATE_PROCESSED / "era5land_tp_monthly_2010_2024.nc"
REGIONS = ["Spain", "Portugal"]
OUT_DIR = config.FIGURES_DIR / "climate" / "precipitation"

# ---------------- 1. Monthly and annual totals ----------------
eobs_monthly = monthly_totals_from_daily(xr.open_dataset(EOBS_PATH)["rr"])
era5_monthly = xr.open_dataset(ERA5_PATH)["tp"]
assert eobs_monthly.sizes["time"] == 180 and era5_monthly.sizes["time"] == 180
assert np.array_equal(eobs_monthly["time"].values, era5_monthly["time"].values)

eobs_annual = annual_totals(eobs_monthly)
era5_annual = annual_totals(era5_monthly)
years = eobs_annual["year"].values

# ---------------- 2. Pixels and regions ----------------
mask_file = xr.open_dataset(config.IBERIA_MASK)
iberia = mask_file["iberia_mask"].values == 1
country = mask_file["country"].values
compared = iberia & common_pixels([eobs_monthly, era5_monthly])
print(f"pixels compared: {int(compared.sum())} of 1000")

region_masks = {}
for region in REGIONS:
    region_masks[region] = compared & (country == region)
    print(f"  {region}: {int(region_masks[region].sum())} pixels")

# ---------------- 3. Annual series and ratio ----------------
annual_by_region = {}
ratio_by_region = {}
print("\nregional mean of the annual precipitation (mm per year) and ratio E-OBS / ERA5-Land")
for region in REGIONS:
    eobs_series = regional_mean(eobs_annual, region_masks[region]).values
    era5_series = regional_mean(era5_annual, region_masks[region]).values
    annual_by_region[region] = {"E-OBS": eobs_series, "ERA5-Land": era5_series}
    ratio_by_region[region] = ratio_by_year(eobs_annual, era5_annual, region_masks[region]).values
    print(f"\n  {region}")
    print("    year   E-OBS  ERA5-Land  ratio")
    for i in range(len(years)):
        print(f"    {years[i]} {eobs_series[i]:7.0f} {era5_series[i]:10.0f} {ratio_by_region[region][i]:6.2f}")

title = "Annual precipitation, E-OBS v34.0e (stations) vs ERA5-Land (reanalysis), 2010-2024"
print("\nsaved:", plots_eobs_checks.plot_annual_series(years, annual_by_region, ratio_by_region, title,
                                          str(OUT_DIR / "annual_eobs_vs_era5land.png")))

# ---------------- 4. Maps of the mean annual precipitation ----------------
eobs_mean = eobs_annual.mean("year").where(compared).values
era5_mean = era5_annual.mean("year").where(compared).values
ratio_map = eobs_mean / era5_mean
title = "Mean annual precipitation 2010-2024, E-OBS v34.0e vs ERA5-Land"
print("saved:", plots_eobs_checks.plot_mean_annual_maps(mask_file["lat"].values, mask_file["lon"].values,
                                            {"E-OBS": eobs_mean, "ERA5-Land": era5_mean}, ratio_map, title,
                                            str(OUT_DIR / "mean_annual_maps_eobs_vs_era5land.png")))
