# Changelog

## 0.4.0 (2026-12-29)

Changes since 0.3.0.

### Changed

- OTU tracing runs by default after the main analysis; `--no-otu_trace_analysis`, or
  `--include_otu_trace_analysis False`, leaves it out.
- As a consequence, `--response` alone traces that response; `--include_classification_power_analysis` traces before the
  classification; a rerun of a finished analysis adds the tracing; and an error in the tracing ends the command with exit
  code 1, after the main analysis has been stored.
- Responses are processed in batches of 4 instead of 100, which lowers the memory needed at a time. A run that an earlier
  version left between two shuffling cycles cannot be resumed if it has more than 4 responses, and stops with a message:
  finish it with that version, or start again.

### Fixed

- OTU tracing for `pairs` stopped with a missing-file error when `MAX_OCU` excluded some OCU levels; it now traces the
  levels that were processed.
- A shuffle that leaves a balance without variation, or that fails, is recorded as missing, with a message in the log.
- Response files whose names contain underscores are found after preprocessing.
- The README and the reference state how missing values and rare taxa are handled: a missing value stops the run.
- The shuffles of different shuffling cycles repeated one another on Linux with Python up to 3.13: the worker processes
  of every cycle inherited the same random state. Every worker now starts from a fresh one. With `SHUFFLE: response` all
  shuffles could be repeated; with `SHUFFLE: microbiome`, the more the fewer the samples and the OCUs.
- The extreme-value distribution is fitted from a starting point taken from the data. Without one, the fit often stopped
  far from the best one, more often the more samples there were, and p-values and scores were then wrong without a
  message. The new fit is also 2 to 3 times faster. With fewer than about 20 shuffles the distribution remains poorly
  determined by any fit.
- After a run that traced one response, selected with `--response`, a later run without it traces all the responses;
  before, it traced nothing and reported the analysis as completed. A repeated run no longer leaves empty tables beside
  the results. In an output folder where an earlier version traced one response only, set `otu_cumulative_p_value` to
  `false` in `state_CLR.json` and `state_pairs.json`, and run again.
- Raising `SHUFFLE_CYCLES` on a finished run adds the shuffles of the new cycles to the earlier ones, and renews the OTU
  tracing. Before, they were calculated but not kept, although the run counted them. `N_SHUFFLES` may differ between
  cycles.
- OTU tracing fits the extreme-value distribution once for every response and OCU level, instead of once for every
  correlation: the results are the same, and the tracing of `pairs` takes a small part of the time.

## 0.3.0 (2026-10-23)

Changes since 0.2.0.

### Changed

- `compores` without arguments now shows the help and exits, instead of starting the full synthetic demo. Run the
  demo with the new `--demo` option, `compores --demo`, from any folder; from the `CompoRes` folder,
  `compores --config configs/config_synthetic_data.yaml` is the same run. Like every run, `--demo` resumes from the
  results already in `artificial_experiment_output` instead of starting over; delete that folder to rerun the demo
  from scratch.
- `--demo` and `--config` cannot be combined, and `--config` needs a path.
- For backward compatibility, options given without `--config` or `--demo`, e.g.
  `compores --include_otu_trace_analysis`, still run the demo, now with a notice. Give `--demo` or `--config`
  explicitly in new commands and scripts.
- Relative paths in a configuration file are now read relative to the folder of the configuration file, so CompoRes
  runs from any folder. Configuration files written for earlier versions, with paths relative to the folder they were
  run from, still work from that folder, with a warning in the log.
- Installation: a single environment file, `env/compores_env.yml`, pins the tested dependency versions (Python 3.12)
  for Linux and macOS, Apple Silicon included; `mkl`, which is not available for Apple Silicon, is no longer
  installed. `pip install -e .` installs CompoRes into the environment and adds the `compores` command.
- Outlier removal is off unless `OUTLIERS_REMOVAL` is set in the configuration file. It is experimental, and no longer
  documented or set in the bundled configuration files.

### Added

- The `compores` command, and the `--demo` option.
- A heatmap of the SparCC taxon correlations, ordered by the hierarchical clustering that the OCUs are cut from,
  with its dendrogram, in `plots/taxa_correlation_clustering/`.
- `report.html`, written to the output folder at the end of every run: an overview of the results to open in a
  browser, with the response ranking, the plots and best balances of every response, the taxon clustering heatmap,
  and links to all result files.
- A quick synthetic test, `configs/config_synthetic_data_quick.yaml`, about 10 times faster than the full demo.
- Documentation: a restructured README, a synthetic-data tutorial (`docs/tutorial.md`) and a reference
  (`docs/reference.md`).

### Fixed

- Runs failed with pandas 3 (read-only arrays under Copy-on-Write; `DataFrame.stack` keeping missing values), and the
  power analysis failed with NumPy 2.4 and later, which removed `np.trapz`; it also no longer uses the `vert` option
  of matplotlib's box plots, which matplotlib 3.13 removes.
- `--deduplicate`, `--include_otu_trace_analysis` and `--include_classification_power_analysis` treated `False` as
  true; they now take the flag alone, or `True`/`False`.
- The power analysis failed on macOS, whose bash 3.2 lacks `wait -n`. When the power-analysis script fails, CompoRes
  now stops with an error instead of reporting it as finished.

### Tests and CI

- `pytest` runs the fast tests by default, including an end-to-end run of the quick synthetic test and tests of the
  command line; the slow power-analysis test is optional (`pytest -m slow`, and in CI the manually started Slow Tests
  workflow).
- CI runs on Python 3.12 with the pinned environment. It runs when the code, tests, configuration files, environment
  file or packaging change, selected by GitHub's `paths` filter instead of the third-party `tj-actions/changed-files`
  action, and now fails when tests fail (the exit status of `pytest` was hidden by `tee`).
- Running the tests from the repository folder no longer deletes the demo results in `artificial_experiment_output`,
  and a second test run no longer fails on the test outputs left by the first.
- The tests no longer open plot windows on macOS, which could make the test run wait for them to be closed.
