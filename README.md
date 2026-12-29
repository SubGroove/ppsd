# Quick noise level plots (PPSD)

`ppsd` is a quick tool for plotting noise levels. It computes a probabilistic power spectral density (PPSD) for each channel in one or more waveform files, using the responses in one or more StationXML files.

It uses the [ObsPy `PPSD` class](https://docs.obspy.org/packages/autogen/obspy.signal.spectral_estimation.PPSD.html), which is based on the method of [McNamara and Buland (2004)](https://doi.org/10.1785/012003001). See [References](#references).

For example, this is the PPSD of the vertical channel of station UW.OSQM for most of December 2026. The gray lines are the Peterson (1993) high and low noise models:

![PPSD of UW.OSQM..HHZ, with noise models and a time coverage panel](docs/UW_OSQM__H_H_Z.png)

If you need a more complex tool, see [ObsPy](https://docs.obspy.org/packages/autogen/obspy.signal.spectral_estimation.PPSD.html), to use the `PPSD` class in your own code, or the [EarthScope Noise Toolkit](https://github.com/iris-edu/noise-toolkit), a set of scripts for computing and storing PSDs, microseism energy and polarization.

## Requirements and setup

Requires Python 3.9 or later, NumPy, Matplotlib 3.9 or later, and [ObsPy](https://www.obspy.org/). Tested with ObsPy 1.5.2.

To install the `ppsd` and `compare-ppsd` commands, with their dependencies, in a virtual environment:

    python3 -m venv venv
    source venv/bin/activate
    python -m pip install git+https://github.com/SubGroove/ppsd.git

On Windows, activate it with `venv\Scripts\activate` instead. Activate the environment in each new terminal before running the commands.

To install from a copy of the repository instead, run `python -m pip install .` in its directory. Add `-e` before the `.` for changes to the scripts to take effect without reinstalling.

## Usage

This opens each plot in a window:

    ppsd data.mseed2 station.xml

Give any number of waveform and StationXML files, in any order, with at least one of each. XML files are recognized by their content, not their names, and all others are read as waveforms:

    ppsd day1.mseed2 day2.mseed2 day3.mseed2 station1.xml station2.xml

Data for the same channel is combined into one PPSD, whichever files it is in. Run the script separately for files that share a channel ID but should not be mixed, such as data recorded at different sites. If several StationXML files describe the same channel and time, the first one given is used, with a warning. If any file cannot be read, the script stops.

To save the plot and the numbers instead:

    ppsd data.mseed2 station.xml --save-plot ppsd.png --save-npz ppsd.npz

If more than one channel is processed, the channel ID is added to each output name, such as `ppsd.XX.STA.00.SHZ.png`. Channels that are missing from the StationXML, or do not record ground motion (such as pressure), are skipped with a warning. If a channel fails, the others are still processed and the exit status is 1.

- `--sid ID`: process only the channel with this source ID, such as `FDSN:XX_STA_00_S_H_Z` or `XX.STA.00.SHZ`. Output names are then used as given.
- `--save-plot PATH`: save the plot; the extension sets the format
- `--save-npz PATH`: save the histogram, its axes and the window times; `--help` lists the arrays
- `--show`: open the windows even when saving
- `--fill-gaps`: fill short gaps by linear interpolation and use those windows. By default, one-hour windows containing gaps are skipped. Windows with less than 90% real data are always skipped.
- `--max-gap SECONDS`: longest gap to fill with `--fill-gaps`, 1 second by default; longer gaps still split the data. Use `inf` to fill every gap.
- `--zero-fill`: fill with zeros instead of interpolating with `--fill-gaps`. This distorts the result more if the data has an offset.
- `--version`: print the version

To plot saved NPZ files again, see [Plotting saved PPSDs](#plotting-saved-ppsds). To compare two of them, see [Comparing two PPSDs](#comparing-two-ppsds).

Choosing `--max-gap`: keep it to 2 seconds or less if periods over 10 seconds matter. In simulations of a broadband sensor with the global noise models, typical errors at those periods were about 0.1 dB for 1 second gaps, up to 0.7 dB for 2 seconds and up to 4 dB for 5 seconds. Periods of 5 seconds and shorter stayed within about 0.6 dB even for 60 second gaps. Short-period sensors, such as geophones, are more sensitive: do not rely on filled windows for periods over 20 seconds.

The panel at the bottom of the plot shows time coverage, in two rows:

- Top, green: data read from the files
- Top, red: gaps, or overlaps with conflicting data. Short ones may be too thin to see. With `--fill-gaps`, gaps longer than `--max-gap` are white instead.
- Bottom, blue: one-hour windows used in the PPSD
- Bottom, gray: windows computed but excluded, such as those with too little real data
- White: no data (top) or no window (bottom), such as where a gap leaves less than an hour of continuous data

The channel ID in the StationXML must match the data, including the location code. ObsPy 1.5.2 cannot read miniSEED 3, so convert such files to miniSEED 2 first. In these examples, the `.mseed2` files are miniSEED 2.

## Plotting saved PPSDs

Give `ppsd` files saved with `--save-npz`, instead of waveforms and StationXML, to plot them again:

    ppsd ppsd.npz --save-plot ppsd.png

The plot is the same, except that the time coverage panel shows only the windows used, because the files do not record the data, gaps or excluded windows.

Each file gets its own plot. With more than one, the channel ID is added to each output name, or the name of the input file if several are for the same channel. NPZ files cannot be combined with waveform or StationXML files, and `--save-npz` and `--fill-gaps` do not apply to them. Files from any version of `ppsd` work.

## Comparing two PPSDs

`compare-ppsd` plots the differences between two files saved with `--save-npz`, such as the same channel before and after a change, two sensors side by side, or two sites:

    ppsd before.mseed2 station.xml --save-npz before.npz
    ppsd after.mseed2 station.xml --save-npz after.npz
    compare-ppsd before.npz after.npz --save-plot difference.png

All differences are the second file (B) minus the first (A), so positive values in dB mean that B is noisier. The plot has both PPSDs, their median and 10th to 90th percentiles, the differences between those percentiles in dB, and the difference in probability at each period and power. The median difference at a few periods is also printed.

This example compares the two horizontal channels of station UW.OSQM, east (A) and north (B). The north channel is noisier at periods over about 20 seconds:

![Comparison of the PPSDs of UW.OSQM..HHE and UW.OSQM..HHN](docs/UW_OSQM__H_H_EN-compare.png)

- `--labels A B`: names to use in the plot, instead of the channel IDs or file names
- `--common-times`: compare only the windows that are in both files. The dB panel and the printed summary then show the median difference between windows at the same times, and the panel shows their 10th to 90th percentile range. Use this for sensors running at the same time, so that changes in the noise over time do not affect the result. Windows are paired if they start within 15 minutes of each other. This needs files saved by `ppsd` 1.1.0 or later.
- `--save-plot PATH`, `--show`, `--version`: as for `ppsd`

The channels can have different sampling rates, but only periods in both files are compared. In that case, do not rely on differences at periods over about 150 seconds, which are hatched in the plot: they can be wrong by several dB, because few spectral values are averaged there.

## References

- McNamara, D. E., and R. P. Buland (2004). Ambient noise levels in the continental United States. *Bulletin of the Seismological Society of America*, 94(4), 1517–1527. <https://doi.org/10.1785/012003001>. Describes the PPSD method.
- Peterson, J. R. (1993). Observations and modeling of seismic background noise. U.S. Geological Survey Open-File Report 93-322. <https://doi.org/10.3133/ofr93322>. Defines the high and low noise models shown on the plots.
- ObsPy [`PPSD` class documentation](https://docs.obspy.org/packages/autogen/obspy.signal.spectral_estimation.PPSD.html): the implementation used by this script, including how it differs from the paper.
- ObsPy [PPSD tutorial](https://docs.obspy.org/tutorial/code_snippets/probabilistic_power_spectral_density.html): how to compute and interpret a PPSD.

## Changes

See [CHANGELOG.md](CHANGELOG.md).

## License

Copyright 2026 Chad Trabant. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
