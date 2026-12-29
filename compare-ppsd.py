#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copyright 2026 Chad Trabant (https://orcid.org/0000-0002-6184-3568)
"""Compare two PPSDs saved by ppsd.py, and plot the differences.

Takes two NPZ files made with ppsd.py --save-npz, A and B. They can hold any two
channels, such as the same one before and after a change, two sensors side by side,
or two sites. All differences are B minus A, so positive values in dB mean that B is
noisier. The plots are shown in a window unless an output file is requested:

- both PPSDs, on the same scales
- the median, and the range from the 10th to the 90th percentile, of each
- the differences between those percentiles, in dB, or with --common-times, the median
  and range of the differences between windows at the same times
- the difference in probability at each period and power, in percentage points

If the files cover different times, changes in the noise over time are part of the
difference. Use --common-times to compare only the windows that are in both files.

Method:

- Period bins depend on the sampling rate. Where they do not line up, the percentiles
  of B are interpolated to the periods of A, and probabilities are taken from the
  nearest period in B, at most 1/16 octave away. Only periods in both files are
  compared.
- Percentiles are calculated from the PSD of each window if both files have them, as
  those from ppsd.py 1.1.0 or later do. Otherwise they are interpolated within the
  1 dB bins of the histograms.
- Percentiles beyond the range of the power bins, -200 to -50 dB, are left out. So are
  such values when comparing windows, because they come from dead or faulty channels.
- With --common-times, each window is paired with the closest one in the other file,
  if they start within 15 minutes of each other and so share at least 75% of their
  hour. Windows start where the data does, so the files are rarely aligned exactly.

Limitations:

- At periods over about 150 s, few spectral values are averaged in each period bin,
  and which ones depends on the sampling rate. If the rates differ, the comparison can
  show differences of several dB there that are not real. The plot marks these periods.

Requires ppsd.py in the same directory, and its requirements.
"""

import argparse
import sys
import textwrap
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

from ppsd import PPSDError, __version__, check_outputs, select_backend

FIGURE_SIZE = (12.8, 12.8)  # inches, when saving
WINDOW_SIZE = (12.8, 9.6)  # inches, when showing, to fit on more screens
LABEL_WIDTH = 70  # characters in each line of a label, to fit above a small panel
PERCENTILES = (10, 50, 90)
REPORT_PERIODS = (0.1, 1, 10, 100)  # seconds, for the printed summary
MAX_OFFSET = np.timedelta64(15, "m")  # between the starts of paired windows
MIN_PAIRED = 0.9  # warn when a smaller fraction of windows is in both files
MIN_WINDOWS = 20  # warn about unreliable percentiles with fewer
LONG_PERIOD = 150  # seconds, unreliable above this when the sampling rates differ

COLOR_A = "#257de0"
COLOR_B = "#f47230"
MODEL_COLOR = "0.35"
POWER_LABEL = "Power [dB rel. 1 (m/s²)²/Hz]"

# One hue for probability. For differences, blue is more likely in A and red in B
PROBABILITY_COLORS = LinearSegmentedColormap.from_list(
    "probability", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIFFERENCE_COLORS = LinearSegmentedColormap.from_list(
    "difference", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8a1720"]
)


@dataclass
class SavedPPSD:
    """The contents of an NPZ file, with P periods, D dB bins and W windows"""

    path: Path
    channel_id: str
    histogram: np.ndarray  # (P, D)
    periods: np.ndarray  # (P,)
    period_edges: np.ndarray  # (P+1,)
    db_edges: np.ndarray  # (D+1,)
    times: np.ndarray  # (W,)
    psds: Optional[np.ndarray]  # (W, P), not in files from ppsd.py 1.0.0

    @property
    def probability(self):
        """Percentage of windows in each bin"""
        return 100 * self.histogram / len(self.times)

    def psds_within(self, outside):
        """Get the PSDs, with values beyond the range of the dB bins replaced"""
        within = (self.psds > self.db_edges[0]) & (self.psds <= self.db_edges[-1])
        return np.where(within, self.psds.astype(np.float64), outside)

    def describe(self):
        """Summarize the windows and the time they cover"""
        start = np.datetime_as_string(self.times[0], unit="m")
        end = np.datetime_as_string(self.times[-1] + np.timedelta64(1, "h"), unit="m")
        return f"{len(self.times)} windows, {start} to {end}"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.partition("\n\nMethod:")[0],  # keep the help short
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument("a", type=Path, metavar="A", help="NPZ file to compare with")
    parser.add_argument("b", type=Path, metavar="B", help="NPZ file to compare")
    parser.add_argument(
        "--labels",
        nargs=2,
        metavar=("A", "B"),
        help="names to use in the plot (default: the channel IDs, or the file names "
        "if the IDs are the same)",
    )
    parser.add_argument(
        "--common-times",
        action="store_true",
        help="compare only the windows that are in both files, and show the median "
        "and range of their differences; needs files from ppsd.py 1.1.0 or later",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        metavar="PATH",
        help="save the plot; the extension sets the format, such as .png or .pdf",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="show the plot window even when saving",
    )
    return parser.parse_args()


def load_ppsd(path):
    """Read and check an NPZ file from ppsd.py"""
    names = ("histogram", "period_centers", "period_edges", "db_edges", "times")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [name for name in (*names, "channel_id") if name not in data]
            if missing:
                raise PPSDError(
                    f"{path} is not from ppsd.py --save-npz, it has no "
                    f"{', '.join(missing)}"
                )
            histogram, periods, period_edges, db_edges, times = (
                data[name] for name in names
            )
            channel_id = str(data["channel_id"])
            psds = data["psds"] if "psds" in data else None
    except (PPSDError, OSError):
        raise
    except Exception as err:  # NumPy raises many types for files that are not NPZ
        raise PPSDError(f"cannot read {path}, it is not a valid NPZ file") from err

    shape = (len(periods), len(db_edges) - 1) if periods.ndim and db_edges.ndim else ()
    if (
        histogram.shape != shape
        or len(periods) < 2
        or period_edges.shape != (len(periods) + 1,)
        or times.ndim != 1
        or times.dtype.kind != "M"
        or (psds is not None and psds.shape != (len(times), len(periods)))
    ):
        raise PPSDError(f"the arrays in {path} do not have the expected shapes")
    if not len(times):
        raise PPSDError(f"{path} contains no windows")
    if (histogram.sum(axis=1) != len(times)).any():
        raise PPSDError(f"the histogram in {path} does not match its window times")

    return SavedPPSD(
        path, channel_id, histogram, periods, period_edges, db_edges, times, psds
    )


def nearest(times, others, prefer_later):
    """Find the index of the closest of others, which are sorted, for each time"""
    after = np.searchsorted(others, times).clip(1, max(len(others) - 1, 1))
    after = np.minimum(after, len(others) - 1)
    before = np.maximum(after - 1, 0)
    to_before = np.abs(times - others[before])
    to_after = np.abs(others[after] - times)
    later = to_after <= to_before if prefer_later else to_after < to_before
    return np.where(later, after, before)


def pair_windows(times_a, times_b):
    """Find windows that are each other's closest, as indexes into A and B

    Ties are broken in opposite directions, so that windows starting exactly halfway
    between two in the other file are still paired.
    """
    to_b = nearest(times_a, times_b, prefer_later=False)
    to_a = nearest(times_b, times_a, prefer_later=True)
    index_a = np.arange(len(times_a))
    paired = to_a[to_b] == index_a
    paired &= np.abs(times_b[to_b] - times_a) <= MAX_OFFSET
    return index_a[paired], to_b[paired]


def select_windows(ppsd, indexes):
    """Keep only some windows, counting them the same way as ObsPy"""
    psds = ppsd.psds[indexes]
    bins = len(ppsd.db_edges) - 1
    # Values beyond the range of the bins count in the first and last ones
    found = np.searchsorted(ppsd.db_edges, psds, side="left") - 1
    found = found.clip(0, bins - 1)
    histogram = np.array([np.bincount(column, minlength=bins) for column in found.T])
    return replace(ppsd, histogram=histogram, times=ppsd.times[indexes], psds=psds)


def match_times(a, b, common_times):
    """Pair the windows if requested, and otherwise warn if many are not in both"""
    index_a, index_b = pair_windows(a.times, b.times)
    if common_times:
        for ppsd in (a, b):
            if ppsd.psds is None:
                raise PPSDError(
                    f"--common-times needs the PSD of each window, which {ppsd.path} "
                    "does not have; make it again with ppsd.py 1.1.0 or later"
                )
        if not len(index_a):
            raise PPSDError(
                "the files have no windows in common: "
                f"A has {a.describe()}; B has {b.describe()}"
            )
        return select_windows(a, index_a), select_windows(b, index_b)

    count = len(index_a)
    if count < MIN_PAIRED * max(len(a.times), len(b.times)):
        message = (
            f"only {count} of {len(a.times)} windows in A and {len(b.times)} in B are "
            "at the same times; changes in the noise over time are part of the "
            "difference"
        )
        if count:
            old = [str(ppsd.path) for ppsd in (a, b) if ppsd.psds is None]
            message += "; --common-times compares only those windows"
            if old:
                message += (
                    f", but first make {' and '.join(old)} again with ppsd.py 1.1.0 "
                    "or later"
                )
        print(f"Warning: {message}", file=sys.stderr)
    return a, b


def exact_percentiles(ppsd):
    """Find percentiles from the PSDs, as a (percentile, P) array

    Values beyond the dB bins still count, but percentiles that fall there are missing.
    """
    outside = np.where(ppsd.psds > ppsd.db_edges[-1], np.inf, -np.inf)
    with np.errstate(invalid="ignore"):  # from interpolating between infinities
        curves = np.percentile(ppsd.psds_within(outside), PERCENTILES, axis=0)
    return np.where(np.isfinite(curves), curves, np.nan)


def binned_percentiles(ppsd):
    """Estimate percentiles from the histogram, as a (percentile, P) array"""
    cumulative = np.cumsum(ppsd.histogram, axis=1) / len(ppsd.times)
    rows = np.arange(len(ppsd.periods))
    curves = []
    for percentile in PERCENTILES:
        fraction = percentile / 100
        found = (cumulative >= fraction).argmax(axis=1)
        upper = cumulative[rows, found]
        lower = np.where(found > 0, cumulative[rows, found - 1], 0)
        left, right = ppsd.db_edges[found], ppsd.db_edges[found + 1]
        power = left + (right - left) * (fraction - lower) / (upper - lower)
        # The first and last bins also count values beyond their edges
        outside = (found == 0) | (found == ppsd.histogram.shape[1] - 1)
        curves.append(np.where(outside, np.nan, power))
    return np.array(curves)


def interpolate(periods, source_periods, values):
    """Interpolate the last axis of values linearly in the logarithm of period

    Unlike np.interp(), missing values do not spread to periods that match exactly.
    """
    after = np.searchsorted(source_periods, periods).clip(1, len(source_periods) - 1)
    x0, x1 = np.log(source_periods[after - 1]), np.log(source_periods[after])
    weight = (np.log(periods) - x0) / (x1 - x0)
    before_values, after_values = values[..., after - 1], values[..., after]
    result = before_values * (1 - weight) + after_values * weight
    result = np.where(weight < 1e-6, before_values, result)
    return np.where(weight > 1 - 1e-6, after_values, result)


def common_periods(a, b):
    """Find the bins of A within the periods of B, as a slice"""
    if a.db_edges.shape != b.db_edges.shape or not np.allclose(a.db_edges, b.db_edges):
        raise PPSDError("the files have different power bins")
    margin = 1 + 1e-6
    within = np.flatnonzero(
        (a.periods * margin >= b.periods[0]) & (a.periods <= b.periods[-1] * margin)
    )
    if len(within) < 2:
        raise PPSDError("the files have no range of periods in common")
    return slice(within[0], within[-1] + 1)


@dataclass
class Comparison:
    """Differences, B minus A, at the periods in both files"""

    periods: np.ndarray  # (P,)
    period_edges: np.ndarray  # (P+1,)
    curves_a: np.ndarray  # (percentile, P)
    curves_b: np.ndarray
    probability: np.ma.MaskedArray  # (P, D), percentage points, masked if unused
    aligned: bool  # whether A and B have the same period bins
    paired: Optional[np.ndarray]  # (percentile, P), of differences between windows

    @property
    def decibels(self):
        """Difference in each percentile"""
        return self.curves_b - self.curves_a

    @property
    def unreliable(self):
        """Range of periods where a difference may not be real, or None"""
        if self.aligned or self.periods[-1] <= LONG_PERIOD:
            return None
        return max(LONG_PERIOD, self.period_edges[0]), self.period_edges[-1]


def paired_percentiles(a, b, bins):
    """Find percentiles of the differences between paired windows, B minus A"""
    differences = interpolate(a.periods[bins], b.periods, b.psds_within(np.nan))
    differences -= a.psds_within(np.nan)[:, bins]
    unused = np.isnan(differences).all(axis=1).sum()
    if unused:
        print(
            f"Warning: {unused} of {len(differences)} paired windows are left out of "
            "the differences between windows, with all power beyond the range of the "
            "bins in A or B; a channel may have been dead",
            file=sys.stderr,
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice")
        return np.nanpercentile(differences, PERCENTILES, axis=0)


def compare(a, b, paired):
    """Compute the differences; paired means that the windows correspond"""
    bins = common_periods(a, b)
    periods = a.periods[bins]
    logs = np.log(b.periods)
    closest = np.abs(np.log(periods)[:, None] - logs).argmin(axis=1)

    # Use the same method for both files, because their results are subtracted
    exact = a.psds is not None and b.psds is not None
    percentiles = exact_percentiles if exact else binned_percentiles

    probability_a, probability_b = a.probability[bins], b.probability[closest]
    unused = (probability_a == 0) & (probability_b == 0)

    return Comparison(
        periods=periods,
        period_edges=a.period_edges[bins.start : bins.stop + 1],
        curves_a=percentiles(a)[:, bins],
        curves_b=interpolate(periods, b.periods, percentiles(b)),
        probability=np.ma.masked_where(unused, probability_b - probability_a),
        aligned=np.allclose(b.periods[closest], periods, rtol=1e-6, atol=0),
        paired=paired_percentiles(a, b, bins) if paired else None,
    )


def print_summary(comparison):
    """Print the median difference at a few periods"""
    periods = comparison.periods
    if comparison.paired is None:
        name, median = "Difference between medians", comparison.decibels[1]
    else:
        name, median = "Median difference between windows", comparison.paired[1]
    parts = []
    for period in REPORT_PERIODS:
        if periods[0] <= period <= periods[-1]:
            value = interpolate(np.array([period]), periods, median)[0]
            if np.isfinite(value):
                value = round(value, 1) + 0.0  # avoid printing -0.0
                parts.append(f"{value:+.1f} dB at {period:g} s")
    print(f"{name}, B minus A: {', '.join(parts) or 'not available'}")


def choose_labels(a, b, labels):
    """Use the given names, or the simplest ones that differ"""
    if labels:
        return labels
    if a.channel_id != b.channel_id:
        return a.channel_id, b.channel_id
    if a.path.name != b.path.name:
        return a.path.name, b.path.name
    parts_a, parts_b = a.path.resolve().parts, b.path.resolve().parts
    for count in range(2, max(len(parts_a), len(parts_b)) + 1):
        if parts_a[-count:] != parts_b[-count:]:
            return str(Path(*parts_a[-count:])), str(Path(*parts_b[-count:]))
    return a.path.name, b.path.name  # the same file


def plot_text(text):
    """Prepare a label for a plot: wrap it, and keep $ from starting math"""
    return textwrap.fill(text, LABEL_WIDTH).replace("$", r"\$")


def warn_unreliable(a, b, comparison):
    """Warn about results that the data cannot support well"""
    for name, ppsd in (("A", a), ("B", b)):
        if len(ppsd.times) < MIN_WINDOWS:
            print(
                f"Warning: {name} has only {len(ppsd.times)} window(s); its "
                "percentiles are unreliable",
                file=sys.stderr,
            )
    if comparison.unreliable:
        print(
            "Warning: the files have different period bins, as from different sampling "
            f"rates; differences at periods over {LONG_PERIOD} s may not be real",
            file=sys.stderr,
        )


def color_limit(values):
    """Find a limit for a color scale that a few extreme bins do not set"""
    values = np.abs(values[values != 0])
    return np.percentile(values, 99) if values.size else 1.0


def power_limits(a, b, period_range):
    """Find a power range that shows both PPSDs and the noise models"""
    used = np.flatnonzero((a.histogram.sum(axis=0) + b.histogram.sum(axis=0)) > 0)
    values = [a.db_edges[used[0]], a.db_edges[used[-1] + 1]]
    for periods, power in (get_nlnm(), get_nhnm()):
        inside = (periods >= period_range[0]) & (periods <= period_range[1])
        values.extend(power[inside])
    return (
        max(min(values) - 5, a.db_edges[0]),
        min(max(values) + 5, a.db_edges[-1]),
    )


def draw_models(axes):
    """Draw the Peterson noise models"""
    for index, (periods, power) in enumerate((get_nhnm(), get_nlnm())):
        axes.plot(
            periods,
            power,
            color=MODEL_COLOR,
            linewidth=1.2,
            label="Noise models, Peterson (1993)" if index == 0 else None,
        )


def draw_histogram(axes, ppsd, title, limit):
    """Draw one PPSD, leaving empty bins blank"""
    probability = ppsd.probability
    mesh = axes.pcolormesh(
        ppsd.period_edges,
        ppsd.db_edges,
        np.ma.masked_equal(probability, 0).T,
        cmap=PROBABILITY_COLORS,
        vmin=0,
        vmax=limit,
        rasterized=True,
    )
    draw_models(axes)
    axes.set_title(title, fontsize="medium")
    return mesh


def draw_percentiles(axes, comparison, labels):
    """Draw the percentiles of both PPSDs"""
    for name, label, curves, color in (
        ("A", labels[0], comparison.curves_a, COLOR_A),
        ("B", labels[1], comparison.curves_b, COLOR_B),
    ):
        axes.fill_between(
            comparison.periods, curves[0], curves[2], color=color, alpha=0.2, lw=0
        )
        axes.plot(
            comparison.periods,
            curves[1],
            color=color,
            lw=2,
            label=f"{name}: {plot_text(label)}",
        )
    draw_models(axes)
    axes.set_title("Median, with 10th to 90th percentiles shaded", fontsize="medium")
    axes.legend(fontsize="small", loc="best")


def draw_unreliable(axes, comparison):
    """Mark the periods where a difference may not be real"""
    if comparison.unreliable:
        axes.axvspan(
            *comparison.unreliable,
            facecolor="none",
            edgecolor="0.8",
            hatch="//",
            linewidth=0,
            zorder=0,
            label="May not be real, sampling rates differ",
        )


def draw_decibels(axes, comparison):
    """Draw the difference between paired windows, or else in each percentile"""
    draw_unreliable(axes, comparison)
    axes.axhline(0, color="0.5", linewidth=1)
    if comparison.paired is not None:
        low, median, high = comparison.paired
        axes.fill_between(
            comparison.periods,
            low,
            high,
            color="0.8",
            lw=0,
            label="10th to 90th percentile",
        )
        lines = [(median, "Median", "-", 2.2)]
        title = "Difference in power between windows at the same times, B − A"
    else:
        low, median, high = comparison.decibels
        lines = [
            (low, "10th percentile", "--", 1.3),
            (median, "Median", "-", 2.2),
            (high, "90th percentile", ":", 1.8),
        ]
        title = "Difference in power, B − A"
    for values, label, style, width in lines:
        axes.plot(
            comparison.periods,
            values,
            color="0.1",
            linestyle=style,
            linewidth=width,
            label=label,
        )
    low, high = axes.get_ylim()
    if high - low < 2:  # do not magnify tiny differences
        middle = (low + high) / 2
        axes.set_ylim(middle - 1, middle + 1)
    axes.set_title(f"{title} (above zero: B is noisier)", fontsize="medium")
    axes.set_ylabel("Difference [dB]")
    axes.legend(fontsize="small", loc="best", ncols=2)


def draw_comparison(a, b, comparison, labels, size):
    """Draw all the panels, which share a period range"""
    figure = plt.figure(figsize=size, layout="constrained")
    grid = figure.add_gridspec(
        4, 3, width_ratios=[1, 1, 0.03], height_ratios=[1.1, 1.1, 0.8, 1.1]
    )
    axes_a = figure.add_subplot(grid[0, 0])
    axes_b = figure.add_subplot(grid[0, 1], sharex=axes_a, sharey=axes_a)
    percentiles = figure.add_subplot(grid[1, :2], sharex=axes_a, sharey=axes_a)
    decibels = figure.add_subplot(grid[2, :2], sharex=axes_a)
    probability = figure.add_subplot(grid[3, :2], sharex=axes_a, sharey=axes_a)

    limit = color_limit(np.concatenate([p.probability.ravel() for p in (a, b)]))
    title_a = f"A: {plot_text(labels[0])}\n{a.describe()}"
    title_b = f"B: {plot_text(labels[1])}\n{b.describe()}"
    draw_histogram(axes_a, a, title_a, limit)
    mesh = draw_histogram(axes_b, b, title_b, limit)
    figure.colorbar(
        mesh, cax=figure.add_subplot(grid[0, 2]), extend="max", label="Windows [%]"
    )

    draw_percentiles(percentiles, comparison, labels)
    draw_decibels(decibels, comparison)

    limit = color_limit(comparison.probability.compressed())
    mesh = probability.pcolormesh(
        comparison.period_edges,
        a.db_edges,
        comparison.probability.T,
        cmap=DIFFERENCE_COLORS,
        vmin=-limit,
        vmax=limit,
        rasterized=True,
    )
    draw_models(probability)
    draw_unreliable(probability, comparison)
    if comparison.unreliable:
        handles, names = probability.get_legend_handles_labels()
        probability.legend(handles, names, fontsize="small", loc="lower left")
    probability.set_title(
        "Difference in probability, B − A (red: more often in B, blue: in A)",
        fontsize="medium",
    )
    figure.colorbar(
        mesh,
        cax=figure.add_subplot(grid[3, 2]),
        extend="both",
        label="Percentage points",
    )

    period_range = (
        min(a.period_edges[0], b.period_edges[0]),
        max(a.period_edges[-1], b.period_edges[-1]),
    )
    axes_a.set_xscale("log")
    axes_a.set_xlim(period_range)
    axes_a.set_ylim(power_limits(a, b, period_range))
    axes_a.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    for axes in (axes_a, percentiles, probability):
        axes.set_ylabel(POWER_LABEL, fontsize="small")
    axes_b.tick_params(labelleft=False)
    for axes in (axes_a, axes_b, percentiles, decibels, probability):
        axes.grid(color="0.88", linewidth=0.6)
        axes.set_axisbelow(True)
    for axes in (axes_a, axes_b, probability):
        axes.set_xlabel("Period [s]")

    title = "PPSD comparison"
    if a.channel_id not in labels[0] or b.channel_id not in labels[1]:
        title += f": {a.channel_id}"
        if a.channel_id != b.channel_id:
            title += f" (A) and {b.channel_id} (B)"
    if comparison.paired is not None:
        title += ", using only windows in both files"
    figure.suptitle(title.replace("$", r"\$"))
    return figure


def run(args):
    show = args.show or not args.save_plot
    check_outputs(
        argparse.Namespace(
            files=[args.a, args.b], save_plot=args.save_plot, save_npz=None
        )
    )
    select_backend(show)

    a, b = match_times(load_ppsd(args.a), load_ppsd(args.b), args.common_times)
    comparison = compare(a, b, paired=args.common_times)
    labels = choose_labels(a, b, args.labels)
    for name, label, ppsd in (("A", labels[0], a), ("B", labels[1], b)):
        channel = "" if ppsd.channel_id in label else f" ({ppsd.channel_id})"
        print(f"{name}: {label}{channel}: {ppsd.describe()}")
    warn_unreliable(a, b, comparison)
    print_summary(comparison)

    size = FIGURE_SIZE if args.save_plot else WINDOW_SIZE
    figure = draw_comparison(a, b, comparison, labels, size)
    if args.save_plot:
        figure.savefig(args.save_plot)
        print(f"Saved {args.save_plot}")
    if show:
        figure.set_size_inches(WINDOW_SIZE)
        plt.show()


def main():
    try:
        run(parse_args())
    except (PPSDError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
