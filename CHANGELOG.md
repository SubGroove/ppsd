# Changelog

Changes to `ppsd` and `compare-ppsd`, newest first. Versions follow [Semantic Versioning](https://semver.org/).

## 1.2.0 - 2026-12-29

- Plot files saved with `--save-npz` again, by giving them to `ppsd` instead of waveforms and StationXML

## 1.1.0 - 2026-12-29

- Add `compare-ppsd`, which plots the differences between two files saved with `--save-npz`
- Save the PSD of each window with `--save-npz`, as the array `psds`
- Add `pyproject.toml`, so that `pip install` installs the commands `ppsd` and `compare-ppsd`

## 1.0.0 - 2026-12-29

Initial release.

- Compute and plot a PPSD for each channel, combining data from any number of waveform and StationXML files
- Show plots in windows, or save them with `--save-plot`, including the Peterson (1993) noise models and time coverage
- Save the histogram, its axes and the window times as NumPy arrays with `--save-npz`
- Process a single channel, given its source ID, with `--sid`
- Skip windows containing gaps, or fill short gaps with `--fill-gaps`, `--max-gap` and `--zero-fill`
- Exclude windows with too little real data, NaN or infinite values, or an end past the response's time range
