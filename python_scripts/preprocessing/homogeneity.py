"""
Tools to check the homogeneity of the long (1991-2024) soil moisture series by comparing two products:
standardized anomalies per pixel, regional means, and a figure of the difference with the observed
fraction of CCI and the approximate dates of satellite changes.

Also the relative break test of Preimesberger et al. (2021, IEEE TGRS, doi:10.1109/TGRS.2020.3012896,
section III-A), written again with scipy and checked against the authors' code (pybreaks,
https://github.com/TUW-GEO/pybreaks, TsRelBreakTest):
  1. one straight line candidate = a + b * reference, fitted on the two periods together;
  2. difference = candidate - (a + |b| * reference)   (pybreaks uses the absolute value of b);
  3. Wilcoxon-Mann-Whitney (level) and Fligner-Killeen (spread) on the differences before / after.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from scipy import stats

from stl_tools.plots import GRAY, INK, INK_MUTED, save_figure, style_axes

# Changes in the set of merged sensors of ESA CCI SM v09.1 within 1991-2024, read from Preimesberger et al.
# (2025, ESSD, doi:10.5194/essd-17-4305-2025), Fig. 1a. Only the month can be read from the figure.
CCI_V091_SENSOR_CHANGES = [
    ("1991-07", "ERS-1 in"),
    ("1991-12", "SSM/I F08 to F11"),
    ("1995-05", "SSM/I F13 in"),
    ("1996-06", "SSM/I F11 out"),
    ("1997-05", "ERS-2 in"),
    ("1997-12", "TMI in"),
    ("2002-06", "AMSR-E in"),
    ("2003-02", "WindSat in, ERS-2 out"),
    ("2007-01", "ERS to ASCAT-A"),
    ("2009-04", "SSM/I F13 out"),
    ("2010-01", "SMOS in"),
    ("2010-11", "FY-3B in"),
    ("2011-10", "AMSR-E out"),
    ("2012-01", "ASCAT-B in"),
    ("2012-07", "AMSR2 in, WindSat out"),
    ("2013-09", "FY-3C in"),
    ("2014-03", "GPM in"),
    ("2015-04", "SMAP in, TMI out"),
    ("2019-01", "FY-3D in"),
    ("2019-04", "ASCAT-C in"),
    ("2019-08", "FY-3B out"),
    ("2020-02", "FY-3C out"),
    ("2021-11", "ASCAT-A out"),
]


def standardized_anomalies(values, months):
    """
    As zanom (03_masks_aggregation/make_anomalies.py): each value minus the mean of its calendar month,
    divided by ONE standard deviation per pixel (that of its own anomalies).
    values: (n_months, n_pixels); months: (n_months,) calendar month (1-12).
    """
    anomalies = np.full(values.shape, np.nan)
    for month in range(1, 13):
        rows = months == month
        anomalies[rows] = values[rows] - np.nanmean(values[rows], axis=0)
    return anomalies / np.nanstd(anomalies, axis=0)


def calendar_year_means(series, years):
    """Mean of a monthly series for each calendar year. Returns (unique years, means)."""
    unique_years = np.unique(years)
    means = np.full(len(unique_years), np.nan)
    for i in range(len(unique_years)):
        means[i] = np.nanmean(series[years == unique_years[i]])
    return unique_years, means


def months_between(first, last):
    """Number of months from first to last, both "YYYY-MM" (e.g. 1991-01 to 1991-07 is 6)."""
    return (pd.Period(last, "M") - pd.Period(first, "M")).n


def merge_short_periods(series_start, series_end, change_dates, min_months):
    """
    Choose which change dates can be tested. The dates split the series into periods; while some period
    is shorter than min_months, the shortest one is joined with its shorter neighbour (the date between
    them is dropped). Ties: the first shortest period, and the left neighbour.
    series_start: first month of the series; series_end: month AFTER the last one ("YYYY-MM").
    change_dates: sorted list of "YYYY-MM".
    Returns (kept dates, {dropped date: length in months of the short period that made it drop}).
    """
    kept = []
    for date in change_dates:
        kept.append(date)
    dropped = {}
    while len(kept) > 0:
        edges = [series_start] + kept + [series_end]
        lengths = []
        for i in range(len(edges) - 1):
            lengths.append(months_between(edges[i], edges[i + 1]))
        shortest = min(lengths)
        if shortest >= min_months:
            break
        i = lengths.index(shortest)
        # period i lies between kept[i - 1] (on its left) and kept[i] (on its right)
        if i == 0:
            drop = 0
        elif i == len(lengths) - 1:
            drop = i - 1
        elif lengths[i - 1] <= lengths[i + 1]:
            drop = i - 1
        else:
            drop = i
        dropped[kept[drop]] = shortest
        kept.pop(drop)
    return kept, dropped


def period_masks(times, previous_date, tested_date, next_date):
    """
    Months before and after a tested change date. The month of the change goes to "after".
    before: previous_date <= month < tested_date;  after: tested_date <= month < next_date.
    times: monthly DatetimeIndex; dates: "YYYY-MM" (previous_date can be the series start and next_date
    the month after the series end). Returns two boolean arrays (n_months,).
    """
    previous_time = pd.Timestamp(previous_date + "-01")
    tested_time = pd.Timestamp(tested_date + "-01")
    next_time = pd.Timestamp(next_date + "-01")
    times = pd.DatetimeIndex(times)
    before = (times >= previous_time) & (times < tested_time)
    after = (times >= tested_time) & (times < next_time)
    return np.asarray(before), np.asarray(after)


def relative_break_test(candidate, reference, before, after, min_months, min_spearman, max_spearman_p, alpha):
    """
    Relative break test at one change date (Preimesberger et al. 2021, section III-A; pybreaks).
    candidate, reference: monthly series (n_months,) of the product tested (CCI) and the reference.
    before, after: boolean masks of the two periods (period_masks).
    Months where either series is NaN are left out.
    Checks before testing (if one fails, "tested" is False and "reason" says why):
      - at least min_months months in each period;
      - Spearman correlation of candidate and reference over both periods > min_spearman, with
        p-value < max_spearman_p.
    Returns a dict:
      tested, reason, n_before, n_after, spearman, spearman_p,
      intercept, slope            line candidate = intercept + slope * reference (both periods),
      level_change                median difference after minus median difference before,
      wilcoxon_p, mean_break      Wilcoxon-Mann-Whitney, two-sided; break if p <= alpha,
      fligner_statistic, fligner_p, variance_break   Fligner-Killeen around the median; break if p <= alpha.
    """
    result = {"tested": False, "reason": "", "n_before": 0, "n_after": 0, "spearman": np.nan,
              "spearman_p": np.nan, "intercept": np.nan, "slope": np.nan, "level_change": np.nan,
              "wilcoxon_p": np.nan, "mean_break": False, "fligner_statistic": np.nan, "fligner_p": np.nan,
              "variance_break": False}
    valid = np.isfinite(candidate) & np.isfinite(reference)
    use_before = before & valid
    use_after = after & valid
    use_both = use_before | use_after
    result["n_before"] = int(use_before.sum())
    result["n_after"] = int(use_after.sum())
    if result["n_before"] < min_months or result["n_after"] < min_months:
        result["reason"] = "fewer than " + str(min_months) + " months in a period"
        return result

    spearman, spearman_p = stats.spearmanr(candidate[use_both], reference[use_both])
    result["spearman"] = float(spearman)
    result["spearman_p"] = float(spearman_p)
    if not (spearman > min_spearman and spearman_p < max_spearman_p):
        result["reason"] = "Spearman correlation too low or not significant"
        return result

    # 1. One line for the two periods together: candidate = intercept + slope * reference
    fit = stats.linregress(reference[use_both], candidate[use_both])
    result["intercept"] = float(fit.intercept)
    result["slope"] = float(fit.slope)
    # 2. Differences with the rescaled reference (absolute value of the slope, as pybreaks does)
    rescaled_reference = fit.intercept + abs(fit.slope) * reference
    difference = candidate - rescaled_reference
    difference_before = difference[use_before]
    difference_after = difference[use_after]
    result["level_change"] = float(np.median(difference_after) - np.median(difference_before))

    # 3. Level: Wilcoxon-Mann-Whitney (scipy defaults, as pybreaks)
    wilcoxon = stats.mannwhitneyu(difference_before, difference_after, alternative="two-sided")
    result["wilcoxon_p"] = float(wilcoxon.pvalue)
    result["mean_break"] = bool(wilcoxon.pvalue <= alpha)
    # 4. Spread: Fligner-Killeen around the median of each period
    fligner = stats.fligner(difference_before, difference_after, center="median")
    result["fligner_statistic"] = float(fligner.statistic)
    result["fligner_p"] = float(fligner.pvalue)
    result["variance_break"] = bool(fligner.pvalue <= alpha)

    result["tested"] = True
    result["reason"] = "tested"
    return result


RESULT_CLASS_NAMES = ["not tested", "no break", "level break", "spread break", "level and spread break"]


def result_class(result):
    """
    One number that sums up a test result (index in RESULT_CLASS_NAMES):
    0 not tested, 1 no break, 2 break in the level only, 3 break in the spread only, 4 both.
    """
    if not result["tested"]:
        return 0
    if result["mean_break"] and result["variance_break"]:
        return 4
    if result["variance_break"]:
        return 3
    if result["mean_break"]:
        return 2
    return 1


def test_all_dates(candidate, reference, times, kept, series_start, series_end, min_months, min_spearman,
                   max_spearman_p, alpha):
    """
    relative_break_test at every kept change date of one series (a pixel or the mean of a cluster).
    Each date is tested with the months from the previous kept date to the next one (the series start
    and end at the two ends).
    Returns a list with one result dict per kept date, in the same order.
    """
    edges = [series_start] + kept + [series_end]
    results = []
    for i in range(1, len(edges) - 1):
        before, after = period_masks(times, edges[i - 1], edges[i], edges[i + 1])
        result = relative_break_test(candidate, reference, before, after, min_months, min_spearman,
                                     max_spearman_p, alpha)
        results.append(result)
    return results


def smallest_detected_drop(candidate, reference, before, after, steps, min_months, min_spearman, max_spearman_p,
                           alpha):
    """
    Sensitivity of the level test at one date: the smallest drop of the candidate that would be detected.
    The step already present in the series (level_change) is removed first, so that only the sensitivity
    is measured. Then each value of steps (positive, increasing, same units as the series) is subtracted
    from the candidate after the date, until the test gives a level break.
    Returns the first detected step, or NaN if none is detected or the date cannot be tested.
    """
    observed = relative_break_test(candidate, reference, before, after, min_months, min_spearman,
                                   max_spearman_p, alpha)
    if not observed["tested"]:
        return np.nan
    without_step = candidate.copy()
    without_step[after] = without_step[after] - observed["level_change"]
    for step in steps:
        with_drop = without_step.copy()
        with_drop[after] = with_drop[after] - step
        result = relative_break_test(with_drop, reference, before, after, min_months, min_spearman,
                                     max_spearman_p, alpha)
        if result["mean_break"]:
            return float(step)
    return np.nan


def decimal_year(date):
    """ "YYYY-MM" as a decimal year at the start of the month (1991-07 -> 1991.5)."""
    period = pd.Period(date, "M")
    return period.year + (period.month - 1) / 12.0


def plot_sensor_periods(changes, kept, dropped, series_start, series_end, min_months, title, path, show_title=True):
    """
    Which sensor change dates are tested. Top: a time line with two bars, the periods between ALL the
    changes (orange if shorter than min_months) and the periods after merging (the ones the test uses),
    a vertical line and a numbered circle per change (green: tested; red: not tested). Bottom: the
    numbered list of changes with the reason when a date is not tested.
    changes: list of ("YYYY-MM", name); kept, dropped: output of merge_short_periods.
    show_title=False leaves out the figure title (thesis figures, where the LaTeX caption replaces it).
    """
    tested_color = "#1a7f37"
    dropped_color = "#c62828"
    long_color = "#9ec5ee"
    short_color = "#f2b35e"
    merged_colors = ["#2a78d6", "#5f9be3"]

    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.16)
    ax = fig.add_subplot(grid[0])
    list_ax = fig.add_subplot(grid[1])

    # 1. The two bars of periods
    all_dates = []
    for date, name in changes:
        all_dates.append(date)
    bar_rows = [(1.0, all_dates, False), (0.0, kept, True)]
    for y, edge_dates, merged in bar_rows:
        edges = [series_start] + edge_dates + [series_end]
        for i in range(len(edges) - 1):
            length = months_between(edges[i], edges[i + 1])
            if merged:
                color = merged_colors[i % 2]
                text_color = "white"
            elif length >= min_months:
                color = long_color
                text_color = INK
            else:
                color = short_color
                text_color = INK
            left = decimal_year(edges[i])
            width = decimal_year(edges[i + 1]) - left
            ax.barh(y, width, left=left, height=0.45, color=color, edgecolor="white", linewidth=1.2)
            if length >= 9:
                ax.text(left + width / 2, y, str(length), ha="center", va="center", fontsize=7.5,
                        color=text_color)

    # 2. One vertical line and one numbered circle per change; circles of close dates go higher
    levels = [1.55, 1.95, 2.35]
    last_x_at_level = [-1e9, -1e9, -1e9]
    for number in range(1, len(changes) + 1):
        date = changes[number - 1][0]
        x = decimal_year(date)
        if date in kept:
            color = tested_color
            ax.plot([x, x], [-0.3, 1.25], color=color, lw=1.3)
        else:
            color = dropped_color
            ax.plot([x, x], [0.7, 1.25], color=color, lw=1.1, ls="--")
        level = 0
        while level < len(levels) - 1 and x - last_x_at_level[level] < 0.9:
            level = level + 1
        last_x_at_level[level] = x
        y = levels[level]
        ax.plot([x, x], [1.25, y], color=color, lw=0.6, alpha=0.6)
        ax.scatter([x], [y], s=150, color="white", edgecolor=color, linewidth=1.5, zorder=3)
        ax.text(x, y, str(number), ha="center", va="center", fontsize=7, color=color, zorder=4,
                fontweight="bold")

    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["All sensor periods", "Periods used by the test"], fontsize=9, color=INK)
    ax.set_ylim(-0.45, 2.65)
    ax.set_xlim(decimal_year(series_start) - 0.3, decimal_year(series_end) + 0.3)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.set_xticks(range(1991, 2026, 2))
    handles = [plt.Line2D([0], [0], color=tested_color, lw=1.5, label="Tested date"),
               plt.Line2D([0], [0], color=dropped_color, lw=1.2, ls="--", label="Not tested date"),
               plt.Rectangle((0, 0), 1, 1, color=long_color, label=f"Period of {min_months} months or more"),
               plt.Rectangle((0, 0), 1, 1, color=short_color, label=f"Period shorter than {min_months} months"),
               plt.Rectangle((0, 0), 1, 1, color=merged_colors[0], label="Period used by the test")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=8,
              frameon=False, labelcolor=INK_MUTED)
    ax.set_xlabel("Numbers inside the bars: length of the period in months", fontsize=8, color=INK_MUTED,
                  loc="left")

    # 3. Numbered list of the changes, in two columns: number, date, change and status
    list_ax.axis("off")
    n_columns = 2
    per_column = int(np.ceil(len(changes) / n_columns))
    row_step = 0.95 / per_column
    for number in range(1, len(changes) + 1):
        date, name = changes[number - 1]
        if date in kept:
            status = "tested"
            color = tested_color
        else:
            status = f"not tested: leaves a {dropped[date]}-month period"
            color = dropped_color
        column = (number - 1) // per_column
        row = (number - 1) % per_column
        x = column * 0.5
        y = 0.97 - row * row_step
        list_ax.text(x, y, f"{number}.", transform=list_ax.transAxes, fontsize=8.5, color=color,
                     va="top", ha="right", fontweight="bold")
        list_ax.text(x + 0.008, y, date, transform=list_ax.transAxes, fontsize=8.5, color=color, va="top")
        list_ax.text(x + 0.06, y, name, transform=list_ax.transAxes, fontsize=8.5, color=INK, va="top")
        list_ax.text(x + 0.18, y, status, transform=list_ax.transAxes, fontsize=8.5, color=color, va="top")

    if show_title:
        fig.suptitle(title, fontsize=11, color=INK, x=0.06, ha="left")
    return save_figure(fig, path)


def plot_product_difference(time, rows, sensor_dates, title, path):
    """
    One row per region. Left: yearly mean of the standardized anomalies of the two products. Right: their
    monthly difference (thin), its yearly mean (steps) and, on a second axis, the yearly mean observed
    fraction of CCI. Vertical dotted lines: sensor_dates {label: "YYYY-MM"} (approximate dates).
    rows: list of {"label", "first", "second", "first_label", "second_label", "observed"}; "first",
          "second" and "observed" are monthly series (n_months,).
    """
    times = pd.DatetimeIndex(time)
    years = times.year.values
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(17, 3.2 * n_rows + 0.8), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for r in range(n_rows):
        row = rows[r]
        unique_years, first_years = calendar_year_means(row["first"], years)
        unique_years, second_years = calendar_year_means(row["second"], years)
        year_dates = []
        for year in unique_years:
            year_dates.append(pd.Timestamp(f"{year}-07-01"))

        ax = axes[r, 0]
        ax.plot(year_dates, first_years, color="#2a78d6", lw=1.6, marker="o", ms=3, label=row["first_label"])
        ax.plot(year_dates, second_years, color="#e07b00", lw=1.6, marker="o", ms=3, label=row["second_label"])
        ax.axhline(0.0, color=GRAY, lw=0.7)
        style_axes(ax, ylabel="standardized anomaly", title=f"{row['label']}: yearly mean")
        if r == 0:
            ax.legend(fontsize=7, frameon=False, labelcolor=INK_MUTED)

        ax = axes[r, 1]
        difference = row["first"] - row["second"]
        unique_years, difference_years = calendar_year_means(difference, years)
        ax.plot(times, difference, color=GRAY, lw=0.6, alpha=0.7, label="monthly difference")
        step_x = []
        step_y = []
        for i in range(len(unique_years)):
            step_x.extend([pd.Timestamp(f"{unique_years[i]}-01-01"), pd.Timestamp(f"{unique_years[i]}-12-31")])
            step_y.extend([difference_years[i], difference_years[i]])
        ax.plot(step_x, step_y, color=INK, lw=1.8, label="yearly mean of the difference")
        ax.axhline(0.0, color=GRAY, lw=0.7)
        for label in sensor_dates:
            date = pd.Timestamp(sensor_dates[label] + "-01")
            ax.axvline(date, color="#c0392b", lw=0.8, ls=":")
            ax.text(date, 0.98, label, transform=ax.get_xaxis_transform(), rotation=90, fontsize=6.5,
                    color="#c0392b", ha="right", va="top")
        style_axes(ax, ylabel=f"{row['first_label']} - {row['second_label']}",
                   title=f"{row['label']}: difference of standardized anomalies")
        twin = ax.twinx()
        unique_years, observed_years = calendar_year_means(row["observed"], years)
        twin.plot(year_dates, observed_years, color="#2e8b57", lw=1.2, ls="--", label="CCI observed fraction")
        twin.set_ylim(0, 1)
        twin.set_ylabel("CCI observed fraction", color="#2e8b57", fontsize=8)
        twin.tick_params(axis="y", colors="#2e8b57", labelsize=7)
        if r == 0:
            lines = ax.get_legend_handles_labels()
            twin_lines = twin.get_legend_handles_labels()
            ax.legend(lines[0] + twin_lines[0], lines[1] + twin_lines[1], fontsize=7, frameon=False,
                      loc="lower left", labelcolor=INK_MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return save_figure(fig, path)
