"""
Monthly means of the E-OBS daily fields (precipitation rr, mean temperature tg, maximum temperature tx),
on the 0.25 deg analysis grid, 2010-2024. They are the monthly series used afterwards in STL and ROCK PCA,
in the same way as the monthly soil moisture.

Choices (decided on 10-nov-2026):
  - rr: mean daily precipitation of the month in mm per day (not the monthly total), so that the length
    of the month and leap years do not enter the values. Monthly total = value * days of the month.
  - tg, tx: mean of the days of the month, in degrees Celsius.
  - A month gets NaN in a pixel if any day is missing (checked: in 2010-2024 the 981 pixels with data
    have every day and the other 19 pixels of the mask have none, so this rule changes nothing).

Output:
    Data\\climate\\processed\\eobs_{rr,tg,tx}_monthly_2010_2024.nc

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\02_processing\\make_eobs_monthly.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from climate.monthly import monthly_means_from_daily  # noqa: E402
from climate.precipitation import monthly_totals_from_daily  # noqa: E402

# ---------------- settings ----------------
VARIABLES = ["rr", "tg", "tx"]
NEW_UNITS = {"rr": "mm/day", "tg": "Celsius", "tx": "Celsius"}
NEW_LONG_NAMES = {"rr": "mean daily precipitation of the month",
                  "tg": "monthly mean of the daily mean temperature",
                  "tx": "monthly mean of the daily maximum temperature"}
PHYSICAL_RANGE = {"rr": (0.0, 100.0), "tg": (-30.0, 45.0), "tx": (-25.0, 50.0)}
N_MONTHS = 180
N_PIXELS_WITH_DATA = 981
ENCODING = {"zlib": True, "complevel": 4}

mask = xr.open_dataset(config.IBERIA_MASK)["iberia_mask"].values == 1

for var in VARIABLES:
    in_path = config.CLIMATE_PROCESSED / f"eobs_{var}_daily_2010_2024.nc"
    out_path = config.CLIMATE_PROCESSED / f"eobs_{var}_monthly_2010_2024.nc"
    daily = xr.open_dataset(in_path)[var]

    # ---------------- 1. Monthly mean ----------------
    monthly = monthly_means_from_daily(daily).astype("float32")
    monthly.attrs = {
        "units": NEW_UNITS[var],
        "long_name": NEW_LONG_NAMES[var],
        "source": f"{daily.attrs['source']}; monthly mean (NaN if a day is missing) by make_eobs_monthly.py",
    }

    # ---------------- 2. Checks ----------------
    values = monthly.values
    assert monthly.sizes["time"] == N_MONTHS, monthly.sizes
    complete = np.isfinite(values).all(axis=0)
    empty = ~np.isfinite(values).any(axis=0)
    assert int((complete & mask).sum()) == N_PIXELS_WITH_DATA, int((complete & mask).sum())
    assert np.all(complete | empty), "a pixel has data only in some months"
    low, high = PHYSICAL_RANGE[var]
    assert np.nanmin(values) >= low and np.nanmax(values) <= high, (np.nanmin(values), np.nanmax(values))
    if var == "rr":
        # mean daily rate * days of the month must give back the monthly total
        totals = monthly_totals_from_daily(daily)
        rebuilt = monthly * monthly["time"].dt.days_in_month
        assert np.allclose(rebuilt.values, totals.values, equal_nan=True, rtol=1e-5, atol=1e-3)
    print(f"{var}: {monthly.sizes['time']} months, {int((complete & mask).sum())} pixels of the mask with data, "
          f"range {np.nanmin(values):.2f} to {np.nanmax(values):.2f} {NEW_UNITS[var]}")

    # ---------------- 3. Save ----------------
    monthly.to_dataset(name=var).to_netcdf(out_path, encoding={var: ENCODING})
    print("  saved:", out_path)
