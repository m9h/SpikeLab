---
name: oddball_psth
description: Compute and plot a deviant-vs-standard population PSTH for an OpenScope/Allen mouse-Neuropixels session. Loads an ecephys NWB into a SpikeData, enriches it with the spikelab.openscope adapter (per-unit CCF + stimulus event table + running), aligns the population to deviant vs standard stimulus onsets, and saves a population PSTH figure. Use when you want to look at stimulus-evoked population responses split by oddball condition on OpenScope data.
---

# Oddball PSTH (OpenScope mouse Neuropixels)

Builds a **deviant-vs-standard population PSTH** from an OpenScope ecephys
NWB session, using the `spikelab.openscope` adapter to recover the
stimulus structure that SpikeLab's generic NWB loader drops.

## What it does

1. `load_spikedata_from_nwb(session)` → `SpikeData` (spike trains, ms).
2. `enrich_spikedata(sd, session)` attaches:
   - per-unit `ccf_x/ccf_y/ccf_z` + `region` + `peak_channel`,
   - `metadata["stim_table"]` (pandas DataFrame; one row per stimulus
     presentation, with `start_ms`/`stop_ms`, visual columns, `block`,
     and a derived `oddball` ∈ {`standard`, `deviant`, `none`}),
   - `metadata["stim_onsets_ms"]` (visual onset times for
     `SpikeData.align_to_events`),
   - `metadata["running_speed"]`.
3. Splits `stim_table` into deviant and standard onsets, calls
   `sd.align_to_events(onsets, pre_ms, post_ms)` → `SpikeSliceStack`,
   then `to_raster_array(bin_size)` → `(N, T, S)` counts.
4. Population PSTH = mean over units (N) and trials (S), converted to Hz.
   Plots standard and deviant traces on shared axes with onset at t=0.

### Oddball definition

The adapter derives oddball labels by **rarity**: within each
`(stimulus_name, block)` group, the most frequent orientation is the
*standard*; rarer orientations are *deviants*. OpenScope ecephys NWB
rarely ships explicit oddball tags, so this is the portable contrast.
On DANDI:000253 the `init_grating` block has orientation 135° (frequent
→ standard) vs 45° (rare → deviant).

## Run it

The script is standalone and uses only SpikeLab + matplotlib:

```bash
python oddball_psth.py /path/to/sub-XXXXXX_ses-YYYY_ogen.nwb \
    --out ./oddball_out --pre-ms 50 --post-ms 250 --bin-ms 10
# restrict to one stimulus set:
python oddball_psth.py SESSION.nwb --stimulus-set init_grating
```

It writes `<session>_oddball_psth.png` and prints a summary (unit count,
deviant/standard trial counts, peak Hz per condition).

Or import the function:

```python
from oddball_psth import run
summary = run("SESSION.nwb", out_dir="./oddball_out")
```

## Conventions (per spikelab-analysis-implementer)

- All spike times are in **milliseconds**.
- `matplotlib.use("Agg")` before pyplot; `savefig(..., dpi=150)` +
  `close()`, never `show()`.
- Top/right spines removed, outward ticks, axis labels carry units, no
  titles.
- `RateSliceStack`/`SpikeSliceStack` `to_raster_array()` output is
  `(U, T, S)` — units × time bins × slices.

## Notes / limits

- Needs both deviant and standard presentations; behavior- or
  optogenetics-only sessions without a `*presentation*` interval table
  exit with a clear message.
- Enrich **before** any curation/subsetting — CCF attachment is indexed
  by units-table row order and is skipped if `sd.N` no longer matches.
- This is exploratory population EDA, not a single-unit mismatch-negativity
  statistic; for per-unit responses use
  `SpikeSliceStack.responsive_units` / `per_unit_response_regression`.
