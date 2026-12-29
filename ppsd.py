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
"""Quickly compute and plot probabilistic power spectral densities (PPSDs).

A PPSD shows how often each level of ground motion noise occurs at each period.
It is used to judge the noise at a site and the performance of a station.

Reads any number of waveform files, and StationXML files holding the instrument
responses, in any order. XML files are recognized by their content. Each channel
gets its own PPSD, combining its data from all the files. Channels that are not in
the StationXML, or do not record ground motion, are skipped. The plots are shown in
windows unless an output file is requested. They include the Peterson (1993) high
and low noise models for comparison, and the time coverage of the data.

If more than one channel is processed, the channel ID is added to the names of
output files: noise.png becomes noise.IU.ANMO.00.BHZ.png. Use --sid to process
only one channel, which keeps the names as given.

NPZ files saved with --save-npz can be given instead, to plot them again without the
waveforms. Each file gets its own plot, whose time coverage shows only the windows
used. If several files are for the same channel, the name of each input file is added
to the names of the plots instead of the channel ID.

Method:

The calculation and plot are done by the PPSD class of ObsPy, which follows
McNamara and Buland (2004), https://doi.org/10.1785/012003001. This script uses
ObsPy's default settings:

- one-hour windows overlapping by 50%
- in each window, spectra averaged over shorter segments overlapping by 75%
- instrument response removed, with results as acceleration power in dB
  relative to 1 (m/s^2)^2/Hz
- averages over one octave of period, in steps of 1/8 octave
- a histogram of 1 dB bins from -200 to -50 dB

Differences from using ObsPy's PPSD directly:

- Windows containing gaps are skipped. By default, ObsPy fills gaps with zeros
  and uses those windows.
- With --fill-gaps, only gaps up to --max-gap are filled, by linear
  interpolation unless --zero-fill is used. ObsPy fills gaps of any length.
- Windows are left out if they have too little real data, contain NaN or
  infinite values, or extend past the end of the response's time range. ObsPy
  counts them, using the response at the start of the window.
- Segments with timing offsets of up to half a sample are joined. ObsPy treats
  offsets over 1% of a sample as breaks in the data.
- Channels with response units other than displacement, velocity or acceleration
  are skipped. ObsPy needs a setting to handle others, such as pressure, correctly.
- ObsPy's many warnings are reduced to one line for each cause.

Limitations:

- Results are only meaningful at periods where the sensor records ground motion
  above its own noise. Removing the response amplifies instrument noise at other
  periods, such as the long periods of a short-period sensor.
- Earthquakes and other signals are not removed, and count as noise.
- All the waveform files are read into memory together.

This is a quick tool for common cases. If you need a more complex one, see ObsPy,
https://docs.obspy.org, or the EarthScope Noise Toolkit,
https://github.com/iris-edu/noise-toolkit.

Requires ObsPy, NumPy and Matplotlib 3.9 or later. Tested with ObsPy 1.5.2, which
cannot read miniSEED 3.
"""

import argparse
import codecs
import glob
import re
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.backends import BackendFilter, backend_registry
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from obspy import Inventory, Stream, read, read_inventory
from obspy.imaging.cm import obspy_sequential
from obspy.signal import PPSD
from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

__version__ = "1.2.0"

FIGURE_SIZE = (12.8, 9.6)  # inches, twice Matplotlib's default

# Longest gap to fill, in seconds. A straight line only replaces the microseism,
# with periods of about 4 to 8 s, well when the gap is a small part of its period.
# Otherwise energy leaks into longer periods. In simulations of a broadband sensor
# with the global noise models, errors were about 0.1 dB for 1 s gaps, up to 0.7 dB
# for 2 s and up to 4 dB for 5 s, while periods up to 5 s were barely affected.
DEFAULT_MAX_GAP = 1.0
LONG_GAP = 2.0  # warn when filling gaps longer than this

# Colors that ObsPy uses in the time coverage panel, and white for its background
COVERAGE_COLORS = [
    ("g", "Top: data"),
    ("r", "Top: gap or overlap"),
    ("b", "Bottom: windows used"),
    ("0.6", "Bottom: windows excluded"),
    ("w", "Top: no data, bottom: no window"),
]
# NPZ files do not record the data, gaps or excluded windows
SAVED_COVERAGE_COLORS = [("b", "Windows used"), ("w", "No window used")]

MIN_COVERAGE = 0.9  # smallest fraction of real data in a window with filled gaps

# Fewest samples in a one-hour window. ObsPy averages spectra over segments of up to
# a quarter of the window, and each needs at least two samples.
MIN_WINDOW_SAMPLES = 8

# Displacement, velocity and acceleration units that ObsPy can convert
MOTION_UNITS = re.compile(
    r"[NCM]?M(/S|/SEC|/S\*\*2|/\(S\*\*2\)|/SEC\*\*2|/\(SEC\*\*2\))?|M/S/S"
)

EPILOG = """\
arrays in each NPZ file, for P period bins, D dB bins and W windows:
  histogram       (P, D)  number of windows in each bin
  probability     (P, D)  histogram / W, from 0 to 1
  period_centers  (P,)    period bin centers, seconds
  period_edges    (P+1,)  period bin edges, seconds
  db_centers      (D,)    power bin centers, dB relative to 1 (m/s^2)^2/Hz
  db_edges        (D+1,)  power bin edges, same units
  times           (W,)    window start times, UTC datetime64[ns]
  psds            (W, P)  power in each window, same units as the power bins
  channel_id      ()      network.station.location.channel

The first and last dB bins also count values beyond the range of the bins, which
psds holds as they are. Give these files to ppsd to plot them again, or to
compare-ppsd to compare two of them.
"""


class PPSDError(Exception):
    """A problem to report to the user without a traceback"""


class NotMotionError(PPSDError):
    """A channel to skip because it does not record ground motion"""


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
    psds: Optional[np.ndarray]  # (W, P), not in files from ppsd 1.0.0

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


class InterpolatedStream(Stream):
    """A stream that fills gaps by linear interpolation when merged

    PPSD.add() always merges with zeros. Replacing them here, instead of filling
    before add(), lets ObsPy still record where the real data and gaps are.
    """

    def merge(self, method=0, fill_value=None, **kwargs):
        """Merge, ignoring fill_value; conflicting overlaps are gaps too"""
        super().merge(0, fill_value=None, **kwargs)
        for trace in self:
            missing = np.ma.getmaskarray(trace.data)
            if not missing.any():
                continue
            data = trace.data.filled(0).astype(np.float64)
            valid = np.flatnonzero(~missing)
            if len(valid):
                gaps = np.flatnonzero(missing)
                data[gaps] = np.interp(gaps, valid, data[valid])
            trace.data = data
        return self


def gap_length(text):
    """Parse a gap length in seconds, which can be inf for no limit"""
    value = float(text)
    if not value > 0:  # also rejects NaN
        raise argparse.ArgumentTypeError(f"must be greater than zero: {text}")
    return value


def source_id(text):
    """Parse a source ID, returning it as network.station.location.channel"""
    if text.upper().startswith("FDSN:"):
        codes = text[5:].split("_")
        if len(codes) == 6:  # the channel is split into band, source and subsource
            return ".".join(codes[:3] + ["".join(codes[3:])])
    elif text.count(".") == 3:
        return text
    raise argparse.ArgumentTypeError(
        f"must be like FDSN:IU_ANMO_00_B_H_Z or IU.ANMO.00.BHZ: {text}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.partition("\n\nMethod:")[0],  # keep the help short
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="waveform files, such as miniSEED 2, and StationXML files with the "
        "channel responses, at least one of each, in any order; or only NPZ files "
        "from --save-npz, to plot them again",
    )
    parser.add_argument(
        "--sid",
        type=source_id,
        metavar="ID",
        help="process only the channel with this source ID, such as "
        "FDSN:IU_ANMO_00_B_H_Z or IU.ANMO.00.BHZ (default: all channels)",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        metavar="PATH",
        help="save each plot; the extension sets the format, such as .png or .pdf",
    )
    parser.add_argument(
        "--save-npz",
        type=Path,
        metavar="PATH",
        help="save each histogram as compressed NumPy arrays, listed below",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="show the plot windows even when saving output",
    )
    parser.add_argument(
        "--fill-gaps",
        action="store_true",
        help="fill gaps up to --max-gap by linear interpolation and use those "
        "windows; windows with less than "
        f"{MIN_COVERAGE * 100:g}%% real data are still skipped",
    )
    parser.add_argument(
        "--max-gap",
        type=gap_length,
        metavar="SECONDS",
        help="longest gap to fill with --fill-gaps, or inf for no limit; over "
        f"{LONG_GAP:g} can distort periods over 10 s (default: {DEFAULT_MAX_GAP:g})",
    )
    parser.add_argument(
        "--zero-fill",
        action="store_true",
        help="fill with zeros instead of interpolating with --fill-gaps, which "
        "distorts the result more if the data has an offset",
    )
    args = parser.parse_intermixed_args()  # allows files on both sides of options
    if args.zero_fill and not args.fill_gaps:
        parser.error("--zero-fill requires --fill-gaps")
    if args.max_gap is None:
        args.max_gap = DEFAULT_MAX_GAP
    elif not args.fill_gaps:
        parser.error("--max-gap requires --fill-gaps")
    return args


def check_outputs(args):
    """Find output problems before spending time on the computation"""
    outputs = [path for path in (args.save_plot, args.save_npz) if path]
    inputs = {path.resolve() for path in args.files}

    for path in outputs:
        if not path.parent.is_dir():
            raise PPSDError(f"output directory does not exist: {path.parent}")
        if path.is_dir():
            raise PPSDError(f"output is a directory: {path}")
        if path.resolve() in inputs:
            raise PPSDError(f"output would overwrite an input file: {path}")

    if len(outputs) == 2 and outputs[0].resolve() == outputs[1].resolve():
        raise PPSDError("--save-plot and --save-npz are the same file")

    if args.save_plot:
        formats = FigureCanvasBase.get_supported_filetypes()
        if args.save_plot.suffix.lower().lstrip(".") not in formats:
            raise PPSDError(
                f"unsupported plot format: {args.save_plot} "
                f"(use one of: {', '.join(sorted(formats))})"
            )


def channel_path(path, channel_id):
    """Add a channel ID to a file name, before the extension"""
    safe_id = re.sub(r"[^\w.-]", "_", channel_id)  # IDs could contain slashes
    return path.with_name(f"{path.stem}.{safe_id}{path.suffix}")


def select_backend(show):
    """Require a usable display when showing, and do not need one otherwise"""
    if not show:
        matplotlib.use("Agg")
        return

    try:
        backend = plt.get_backend()
    except ImportError as err:
        raise PPSDError(
            f"cannot open a plot window: {err}; use --save-plot without --show"
        ) from err
    if backend.lower() in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE):
        raise PPSDError(
            f"cannot open a plot window with Matplotlib backend {backend!r}; "
            "use --save-plot without --show"
        )


def is_xml(path):
    """Detect XML by its content: the first character is <"""
    with open(path, "rb") as file:
        start = file.read(1024)
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = start.decode("utf-16", errors="ignore")
    else:
        text = start.removeprefix(codecs.BOM_UTF8).decode("latin-1")
    return text.lstrip().startswith("<")


def is_npz(path):
    """Detect NPZ files, which are ZIP files of NumPy arrays

    ObsPy can read waveforms in ZIP files, so those are not enough on their own.
    """
    with open(path, "rb") as file:
        if file.read(4) != b"PK\x03\x04":
            return False
    try:
        with zipfile.ZipFile(path) as archive:
            return any(name.endswith(".npy") for name in archive.namelist())
    except zipfile.BadZipFile:  # damaged, so the name is the only clue
        return path.suffix.lower() == ".npz"


def classify_files(paths):
    """Split the input files into waveforms, metadata and saved NPZ files

    Requires waveforms and metadata, or only NPZ files. Repeated files are dropped.
    """
    waveforms, metadata, saved = [], [], []
    seen = set()
    for path in paths:
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        if is_npz(path):
            saved.append(path)
        else:
            (metadata if is_xml(path) else waveforms).append(path)
    if saved:
        if waveforms or metadata:
            raise PPSDError(
                "NPZ files cannot be combined with waveform or StationXML files"
            )
        return waveforms, metadata, saved
    if not waveforms:
        raise PPSDError("no waveform files given, all the files are XML")
    if not metadata:
        raise PPSDError("no StationXML files given, none of the files are XML")
    return waveforms, metadata, saved


def read_waveform(path):
    """Read a waveform file, returning a stream"""
    try:
        with open(path, "rb") as file:
            start = file.read(22)
        # ObsPy would load these, and pickle files can run any code
        if start[:1] == b"\x80" and b"obspy.core.stream" in start:
            raise PPSDError(f"refusing to read a pickle file, which is unsafe: {path}")
        stream = read(glob.escape(str(path)))  # ObsPy expands wildcards
        stream.traces = [trace for trace in stream if trace.stats.npts]
    except PPSDError:
        raise
    except TypeError as err:  # ObsPy's error for an unrecognized format
        raise PPSDError(
            f"cannot read waveform {path}: {err} "
            "(the installed ObsPy may not support miniSEED 3)"
        ) from err
    except Exception as err:
        raise PPSDError(f"cannot read waveform {path}: {err}") from err

    if not stream:
        raise PPSDError(f"{path} contains no data")
    return stream


def read_waveforms(paths):
    """Read waveform files, returning a combined stream for each channel ID"""
    channels = {}
    for path in paths:
        for trace in read_waveform(path):
            channels.setdefault(trace.id, Stream()).append(trace)
    return dict(sorted(channels.items()))


def check_sampling_rate(stream):
    """Require one sampling rate, high enough for one-hour windows"""
    rates = sorted({trace.stats.sampling_rate for trace in stream})
    if len(rates) != 1:
        found = ", ".join(str(rate) for rate in rates)  # rates can be nearly equal
        raise PPSDError(f"the data must have one sampling rate, found: {found} Hz")
    samples = rates[0] * 3600
    if samples < MIN_WINDOW_SAMPLES:
        raise PPSDError(
            f"the sampling rate of {rates[0]:g} Hz is too low for one-hour windows: "
            f"{samples:.3g} samples per window, at least {MIN_WINDOW_SAMPLES} needed"
        )


def check_channel(channel, channel_id):
    """Reject metadata that ObsPy would fail on, or treat as ground motion"""
    if channel.start_date is None:
        raise PPSDError("the metadata has no start date")
    response = channel.response
    if response is None:
        return  # reported when computing, unless another time range has one

    units = None
    if response.response_stages:
        units = response.response_stages[0].input_units
    if not units and response.instrument_sensitivity:
        units = response.instrument_sensitivity.input_units
    if not units:
        print(
            f"Warning: {channel_id}: the metadata has no input units; "
            "assuming ground motion",
            file=sys.stderr,
        )
    elif not MOTION_UNITS.fullmatch(units.upper()):
        raise NotMotionError(
            f"the response has input units {units}, but only "
            "displacement, velocity and acceleration are supported"
        )


def read_metadata(paths, channel_ids):
    """Read files into one inventory, returned with the channel IDs it contains

    At least one of the requested channels is required.
    """
    inventory = Inventory()
    for path in paths:
        try:
            inventory += read_inventory(glob.escape(str(path)))
        except Exception as err:
            raise PPSDError(f"cannot read metadata {path}: {err}") from err

    available = sorted(
        {
            f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}"
            for net in inventory
            for sta in net
            for cha in sta
        }
    )
    matched = [channel_id for channel_id in channel_ids if channel_id in available]
    if not matched:
        raise PPSDError(
            f"the metadata has no response for {', '.join(channel_ids)}; "
            f"it has: {', '.join(available) or 'no channels'}"
        )
    return inventory, matched


def check_metadata(inventory, channel_id):
    """Require ground motion units in all the metadata for a channel"""
    for net in inventory:
        for sta in net:
            for cha in sta:
                code = f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}"
                if code == channel_id:
                    check_channel(cha, channel_id)


def summarize_warnings(caught):
    """Reduce ObsPy's warning per segment or window to one line per cause"""
    short = no_response = covered = wrong_length = 0
    other = []
    for warning in caught:
        text = str(warning.message)
        if text.startswith("Trace is shorter than"):
            short += 1
        elif "No matching response found" in text:
            no_response += 1
        elif text.startswith("Already covered time spans"):
            covered += 1
        elif text.startswith("Got a piece of data with wrong length"):
            wrong_length += 1
        elif text not in other:
            other.append(text)

    notes = []
    if short:
        notes.append(f"skipped {short} continuous segment(s) shorter than one hour")
    if no_response:
        notes.append(
            f"skipped {no_response} window(s) starting outside the response's "
            "time range in the metadata"
        )
    if covered:
        notes.append(f"skipped {covered} window(s) overlapping others already used")
    if wrong_length:
        notes.append(f"skipped {wrong_length} window(s) with an unexpected length")
    return notes + other


def real_data_fraction(ppsd, starts, ends):
    """Find the fraction of real data in each window, given times in ns

    When filling gaps, times covered by more than one segment do not count. Those
    segments conflict, as identical overlaps were joined, so ObsPy drops them.
    """
    data = np.array([(a.ns, b.ns) for a, b in ppsd.times_data], dtype="int64")
    data[:, 1] += round(ppsd.delta * 1e9)  # each sample covers one interval
    edges = data.ravel()
    steps = np.tile([1, -1], len(data))
    order = np.argsort(edges, kind="stable")
    edges = edges[order]
    depth = np.cumsum(steps[order])[:-1]  # segments between adjacent edges
    real = depth > 0 if ppsd.skip_on_gaps else depth == 1

    # Total real data up to any time, relative to the first edge for precision
    total = np.concatenate([[0], np.cumsum(np.diff(edges) * real)])
    before_start = np.interp(starts - edges[0], edges - edges[0], total)
    before_end = np.interp(ends - edges[0], edges - edges[0], total)
    return (before_end - before_start) / (ends - starts)


def within_response(ppsd, starts, ends):
    """Find windows that end before the response used at their start does"""
    delta = round(ppsd.delta * 1e9)
    within = np.zeros(len(starts), dtype=bool)
    for i, (start, end) in enumerate(zip(starts, ends)):
        for response in ppsd.responses:  # ObsPy also uses the first match
            if response["start_time"].ns <= start <= response["end_time"].ns:
                within[i] = end - delta <= response["end_time"].ns
                break
    return within


def select_windows(ppsd):
    """Find windows to count, as a boolean array, with notes on the others

    ObsPy would otherwise count windows filled mostly or entirely with made-up
    samples, windows containing NaN or infinite samples in the highest power bin,
    and windows where the response changes partway.
    """
    starts = np.array([time.ns for time in ppsd.times_processed], dtype="int64")
    ends = starts + int(ppsd.ppsd_length * 1e9)
    psds = np.array(ppsd.psd_values)
    covered = real_data_fraction(ppsd, starts, ends) >= MIN_COVERAGE
    finite = np.isfinite(psds).all(axis=1)
    within = within_response(ppsd, starts, ends)
    usable = covered & finite & within

    notes = []
    if not covered.all():
        notes.append(
            f"skipped {(~covered).sum()} window(s) with less than "
            f"{MIN_COVERAGE * 100:g}% real data"
        )
    if not finite.all():
        notes.append(
            f"skipped {(~finite).sum()} window(s) containing NaN or infinite values"
        )
    if not within.all():
        notes.append(
            f"skipped {(~within).sum()} window(s) extending past the end of a "
            "response's time range in the metadata"
        )
    # Counted, because an outage is part of how a station performs
    dead = usable & (psds < ppsd.db_bin_edges[0]).all(axis=1)
    if dead.any():
        notes.append(
            f"counted {dead.sum()} window(s) with all power below "
            f"{ppsd.db_bin_edges[0]:g} dB; the channel may have been dead"
        )
    return usable, notes


def group_segments(stream, max_gap, zero_fill):
    """Split a stream at gaps longer than max_gap, with notes on the gaps

    Overlaps with conflicting samples are treated the same way, because those
    samples are replaced when filling gaps.
    """
    stream_type = Stream if zero_fill else InterpolatedStream
    stream.sort(["starttime"])
    limit = max_gap + stream[0].stats.delta / 2  # allow for time rounding

    groups = [stream_type([stream[0]])]
    longest = 0.0
    end = stream[0].stats.endtime
    for trace in stream[1:]:
        start = trace.stats.starttime
        if start > end:
            length = start - end - trace.stats.delta
        else:
            length = min(end, trace.stats.endtime) - start + trace.stats.delta
        if length <= limit:
            groups[-1].append(trace)
            longest = max(longest, length)
            end = max(end, trace.stats.endtime)
        else:
            groups.append(stream_type([trace]))
            end = trace.stats.endtime

    split = len(groups) - 1
    filled = len(stream) - 1 - split
    if not (filled or split):
        return groups, []
    method = "with zeros" if zero_fill else "by interpolation"
    notes = [
        f"filled {filled} gap(s) of up to {max_gap:g} s {method}, "
        f"left {split} longer gap(s) unfilled"
    ]
    if longest > LONG_GAP + stream[0].stats.delta / 2:
        notes.append(
            f"filled gaps as long as {longest:g} s; over {LONG_GAP:g} s, periods "
            "longer than about 10 s may be unreliable"
        )
    return groups, notes


def compute_ppsd(stream, inventory, fill_gaps, max_gap, zero_fill):
    """Compute the PPSD and its histogram, requiring at least one window

    Returned with a boolean array of the windows counted in the histogram.
    """
    channel_id = stream[0].id
    if len({trace.data.dtype for trace in stream}) > 1:
        for trace in stream:  # ObsPy cannot merge different types
            trace.data = trace.data.astype(np.float64)
    gap_notes = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            # Join segments that are contiguous or overlap identically. ObsPy's
            # default leaves them split when timing is off by over 1% of a sample.
            stream.merge(-1, misalignment_threshold=0.5)
            segments = len(stream)
            groups = [stream]
            if fill_gaps:
                groups, gap_notes = group_segments(stream, max_gap, zero_fill)
            ppsd = PPSD(
                stream[0].stats, metadata=inventory, skip_on_gaps=not fill_gaps
            )
            if ppsd.responses:
                # ObsPy fills every gap within one call, so add groups separately
                for group in groups:
                    ppsd.add(group)
        except Exception as err:
            raise PPSDError(f"cannot compute PPSD: {err}") from err

    notes = gap_notes + summarize_warnings(caught)

    if not ppsd.responses:
        raise PPSDError("; ".join(["the metadata has no usable response"] + notes))
    if not ppsd.times_processed:
        message = "; ".join(["no usable one-hour windows"] + notes)
        # Only suggest filling when gaps, not too little data, are the cause
        starts = min(start for start, _ in ppsd.times_data)
        ends = max(end for _, end in ppsd.times_data)
        if (
            not fill_gaps
            and segments > 1
            and ends - starts + ppsd.delta >= ppsd.ppsd_length
            and any("shorter than one hour" in note for note in notes)
        ):
            message += "; --fill-gaps may help if the gaps are short"
        raise PPSDError(message)

    usable, excluded = select_windows(ppsd)
    notes += excluded
    if not usable.any():
        raise PPSDError("; ".join(["no usable one-hour windows"] + notes))

    for note in notes:
        print(f"Warning: {channel_id}: {note}", file=sys.stderr)

    ppsd.calculate_histogram(callback=lambda _: usable)
    return ppsd, usable


def save_npz(ppsd, usable, path):
    """Save the histogram, its axes, and the times and PSDs of the usable windows"""
    times = np.array([time.ns for time in ppsd.current_times_used], dtype="int64")
    # An open file keeps NumPy from appending .npz to the requested name
    with open(path, "wb") as output:
        np.savez_compressed(
            output,
            histogram=ppsd.current_histogram,
            probability=ppsd.current_histogram / ppsd.current_histogram_count,
            period_centers=np.asarray(ppsd.period_bin_centers),
            period_edges=np.asarray(ppsd.period_xedges),
            db_centers=np.asarray(ppsd.db_bin_centers),
            db_edges=np.asarray(ppsd.db_bin_edges),
            times=times.astype("datetime64[ns]"),
            psds=np.array(ppsd.psd_values, dtype=np.float32)[usable],
            channel_id=np.array(ppsd.id),
        )


def load_ppsd(path):
    """Read and check an NPZ file from ppsd"""
    names = ("histogram", "period_centers", "period_edges", "db_edges", "times")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [name for name in (*names, "channel_id") if name not in data]
            if missing:
                raise PPSDError(
                    f"{path} is not from ppsd --save-npz, it has no "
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


def add_coverage_legend(figure, colors=COVERAGE_COLORS):
    """Explain the colors of the time coverage panel, below it"""
    handles = [
        Patch(facecolor=color, edgecolor="0.3", linewidth=0.5, label=label)
        for color, label in colors
    ]
    figure.legend(
        handles=handles,
        title="Time coverage",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncols=len(handles),
        fontsize="small",
        title_fontsize="small",
    )


def process_channel(stream, inventory, args, show):
    """Compute the PPSD for one channel, then save and draw it as requested"""
    channel_id = stream[0].id
    check_sampling_rate(stream)
    check_metadata(inventory, channel_id)
    ppsd, usable = compute_ppsd(
        stream, inventory, args.fill_gaps, args.max_gap, args.zero_fill
    )

    times = ppsd.current_times_used
    print(
        f"{channel_id}: {len(times)} windows, "
        f"{min(times)} to {max(times) + ppsd.ppsd_length}"
    )

    if args.save_npz:
        save_npz(ppsd, usable, args.save_npz)
        print(f"Saved {args.save_npz}")

    if args.save_plot or show:
        # Not plot(filename=...), which closes the figure before it can be shown
        with plt.rc_context({"figure.figsize": FIGURE_SIZE}):
            figure = ppsd.plot(show=False)
        add_coverage_legend(figure)
        if args.save_plot:
            figure.savefig(args.save_plot)
            print(f"Saved {args.save_plot}")
        if not show:
            plt.close(figure)


def draw_saved(saved):
    """Draw a PPSD from an NPZ file, in the style of ObsPy's PPSD.plot()"""
    figure = plt.figure(figsize=FIGURE_SIZE)
    axes = figure.add_axes([0.12, 0.3, 0.90, 0.6])
    mesh = axes.pcolormesh(
        saved.period_edges,
        saved.db_edges,
        saved.probability.T,
        cmap=obspy_sequential,
        vmin=0,
        vmax=30,
        zorder=-1,
    )
    figure.colorbar(mesh, ax=axes, label="[%]")
    for periods, power in (get_nhnm(), get_nlnm()):
        axes.plot(periods, power, color="0.4", linewidth=2, zorder=10)
    axes.set_xscale("log")
    axes.set_xlim(0.01, 179)
    axes.set_ylim(saved.db_edges[0], saved.db_edges[-1])
    axes.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes.grid(True, which="both")
    axes.set_xlabel("Period [s]")
    axes.set_ylabel("Amplitude [$m^2/s^4/Hz$] [dB]")
    times = np.sort(saved.times)
    first, last = np.datetime_as_string(times[[0, -1]], unit="D")
    axes.set_title(f"{saved.channel_id}   {first} -- {last}  ({len(times)} segments)")

    coverage = figure.add_axes([0.15, 0.17, 0.7, 0.04])
    coverage.set_yticks([])
    # Join overlapping windows, which would otherwise be thousands of shapes
    window = np.timedelta64(1, "h")
    breaks = np.flatnonzero(np.diff(times) > window) + 1
    for block in np.split(times, breaks):
        coverage.axvspan(block[0], block[-1] + window, facecolor="b", linewidth=0)
    coverage.xaxis_date()
    coverage.autoscale_view()
    plt.setp(coverage.get_xticklabels(), rotation=30, ha="right")
    add_coverage_legend(figure, SAVED_COVERAGE_COLORS)
    return figure


def plot_saved(paths, args, show):
    """Plot each NPZ file"""
    if args.save_npz:
        raise PPSDError("--save-npz cannot be used with NPZ files as input")
    if args.fill_gaps:
        raise PPSDError("--fill-gaps cannot be used with NPZ files, it needs waveforms")

    files = [load_ppsd(path) for path in paths]
    if args.sid:
        selected = [saved for saved in files if saved.channel_id == args.sid]
        if not selected:
            channel_ids = dict.fromkeys(saved.channel_id for saved in files)
            raise PPSDError(
                f"the NPZ files have no data for {args.sid}; "
                f"they have: {', '.join(channel_ids)}"
            )
        files = selected

    outputs = [args.save_plot] * len(files)
    if args.save_plot and len(files) > 1:
        names = [saved.channel_id for saved in files]
        if len(set(names)) < len(names):
            names = [saved.path.stem for saved in files]
        outputs = [channel_path(args.save_plot, name) for name in names]
        if len(set(outputs)) < len(outputs):
            raise PPSDError(
                "NPZ files for the same channel need different names, to name the plots"
            )
        for output in outputs:
            check_outputs(argparse.Namespace(**{**vars(args), "save_plot": output}))

    for saved, output in zip(files, outputs):
        print(f"{saved.channel_id}: {saved.describe()}")
        figure = draw_saved(saved)
        if output:
            figure.savefig(output)
            print(f"Saved {output}")
        if not show:
            plt.close(figure)
    if show:
        plt.show()


def run(args):
    """Process each channel, returning the number that failed"""
    show = args.show or not (args.save_plot or args.save_npz)
    check_outputs(args)
    select_backend(show)

    waveforms, metadata, saved = classify_files(args.files)
    if saved:
        plot_saved(saved, args, show)
        return 0
    channels = read_waveforms(waveforms)
    if args.sid:
        if args.sid not in channels:
            raise PPSDError(
                f"the waveform files have no data for {args.sid}; "
                f"they have: {', '.join(channels)}"
            )
        channels = {args.sid: channels[args.sid]}
    inventory, matched = read_metadata(metadata, list(channels))
    for channel_id in channels:
        if channel_id not in matched:
            print(
                f"Warning: {channel_id}: skipped, not in the metadata",
                file=sys.stderr,
            )

    # Depends on the selected waveforms alone, so that names do not vary with metadata
    channel_args = {channel_id: args for channel_id in matched}
    if len(channels) > 1:
        for channel_id in matched:
            named = argparse.Namespace(**vars(args))
            if args.save_plot:
                named.save_plot = channel_path(args.save_plot, channel_id)
            if args.save_npz:
                named.save_npz = channel_path(args.save_npz, channel_id)
            check_outputs(named)
            channel_args[channel_id] = named

    computed = failed = 0
    for channel_id in matched:
        try:
            process_channel(
                channels[channel_id], inventory, channel_args[channel_id], show
            )
            computed += 1
        except NotMotionError as err:
            print(f"Warning: {channel_id}: skipped, {err}", file=sys.stderr)
        except PPSDError as err:  # the other channels may still work
            print(f"Error: {channel_id}: {err}", file=sys.stderr)
            failed += 1

    if not (computed or failed):
        raise PPSDError("no channels to process, all were skipped")
    if show and computed:
        plt.show()  # opens a window for every channel at once
    return failed


def main():
    try:
        failed = run(parse_args())
    except (PPSDError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
