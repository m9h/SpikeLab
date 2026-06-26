---
name: pool_qc_sweep
description: Run a quality-control sweep across one or more OpenScope/Allen mouse-Neuropixels sessions (one per READY dandiset). For each session it loads the ecephys NWB into a SpikeData, enriches it with the spikelab.openscope adapter (CCF + stimulus + running + Allen QC metrics), reports unit count and CCF/region/stim/running coverage, then applies SpikeLab's curate_by_* filters and reports how many units survive each. Use to compare unit yield and QC pass rates across OpenScope sessions/dandisets.
---

# Pool QC Sweep (OpenScope mouse Neuropixels)

A pooled, per-session **quality-control sweep** over OpenScope ecephys
NWB sessions. Intended to run one session per READY dandiset
(`000253` / `000248` / `000563` / `000690`), but accepts any list of NWB
paths.

## What it does, per session

1. `load_spikedata_from_nwb(path)` → `SpikeData`.
2. `enrich_spikedata(sd, path)` adds per-unit CCF + region +
   `peak_channel`, the stimulus event table, the running series, and the
   precomputed **Allen QC metrics** from the units table (`snr`,
   `isi_violations`, `firing_rate`, …) so the SNR/ISI curation filters
   can use stored values rather than needing raw waveforms (these sorted
   NWB files carry no raw traces).
3. Reports: unit count; CCF link method + columns + finite/distinct
   coords + region count; whether stimulus and running are present.
4. Applies each `curate_by_*` filter independently against the full
   enriched SpikeData and reports survivors:
   - `curate_by_min_spikes`
   - `curate_by_firing_rate`
   - `curate_by_isi_violations` (uses carried `isi_violations` if any)
   - `curate_by_snr` (uses carried `snr` if present; else "n/a")

Filters that have neither a precomputed metric nor raw waveforms are
reported as `n/a (...)` rather than crashing.

## Run it

```bash
python pool_qc_sweep.py \
    /data/sub-647836_ses-..._ogen.nwb \
    /data/sub-631570_ses-..._ogen.nwb \
    --out pool_qc_report.json \
    --min-spikes 100 --min-rate-hz 0.1 --max-isi 0.5 --min-snr 1.0
```

Prints a per-session summary table and (with `--out`) writes the full
report as JSON. Or import:

```python
from pool_qc_sweep import sweep_session
rep = sweep_session("SESSION.nwb", min_spikes=100)
```

## Memory note

Sessions are processed one at a time and released (`del` + `gc.collect()`)
before the next, so peak memory is a single session. On shared
unified-memory machines (CPU+GPU share RAM), do **not** hold multiple
multi-GB sessions live at once.

## READY-pool status (from the validated pipeline)

- **READY, real absolute CCF:** 000253, 000248, 000563, 000690.
- **No absolute CCF (region/probe-space only, needs registration):**
  001191 (Loop), 001637 (PredProc-Ecephys). These still load and enrich:
  `ccf_*` come back NaN, region labels are kept where present, and the
  adapter logs a note. The sweep reports them with
  `ccf_distinct_coords=0` and a `note` — no crash.

## Conventions

- All spike times are in **milliseconds**.
- Curation returns `(sd_out, {"metric", "passed"})`; the sweep counts the
  `passed` boolean mask. Per `spikelab-analysis-implementer`, curation
  uses library methods only — no custom QC logic here.
