"""
Which ESA CCI SM sensor change dates are tested for breaks (decided on 25-nov-2026).

The break test of Preimesberger et al. (2021, doi:10.1109/TGRS.2020.3012896, section III-A) compares the
months before and after a sensor change. The authors dropped the dates that left periods shorter than one
year (section II-A), without saying which date of a close pair they dropped. Our rule: while some period is
shorter than 12 months, join the shortest period with its shorter neighbour (drop the date between them).

Dates: sensor changes of v09.1 within 1991-2024 read from Preimesberger et al. (2025), Fig. 1a
(preprocessing/homogeneity.py, CCI_V091_SENSOR_CHANGES).

Output:
    figures\\stl\\03_long_series\\cci_sensor_periods_tested_1991_2024.png

Usage (from CarpetaDeTrabajo):
    python python_scripts\\02_preprocessing\\plot_cci_sensor_periods.py
"""
import sys
from pathlib import Path

# Let Python find config.py and the packages that are in python_scripts/
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing.homogeneity import (CCI_V091_SENSOR_CHANGES, merge_short_periods,  # noqa: E402
                                       plot_sensor_periods)

# ---------------- settings ----------------
SERIES_START = "1991-01"   # first month of the series
SERIES_END = "2025-01"     # month after the last one (the series ends in 2024-12)
MIN_MONTHS = 12            # shortest period allowed
OUT_PATH = config.FIGURES_DIR / "stl" / "03_long_series" / "cci_sensor_periods_tested_1991_2024.png"

# ---------------- 1. Choose the dates ----------------
change_dates = []
for date, name in CCI_V091_SENSOR_CHANGES:
    change_dates.append(date)
kept, dropped = merge_short_periods(SERIES_START, SERIES_END, change_dates, MIN_MONTHS)
print(f"tested: {len(kept)} of {len(change_dates)} dates")
for date in kept:
    print("  tested:    ", date)
for date in dropped:
    print("  not tested:", date, f"({dropped[date]}-month period)")

# ---------------- 2. Figure ----------------
title = ("ESA CCI SM v09.1 sensor changes within 1991-2024 (Preimesberger et al. 2025, Fig. 1a): dates tested "
         "for breaks\nRule: while a period is shorter than 12 months, join the shortest period with its "
         "shorter neighbour")
print("saved:", plot_sensor_periods(CCI_V091_SENSOR_CHANGES, kept, dropped, SERIES_START, SERIES_END,
                                    MIN_MONTHS, title, str(OUT_PATH), show_title=False))   # the thesis figure has no title (16-dec-2026): the LaTeX caption replaces it
