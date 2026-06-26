"""OpenScope/Allen mouse-Neuropixels adapter for SpikeLab.

SpikeLab's generic ``load_spikedata_from_nwb`` reads the Units-table spike
trains (and, with the Allen-style ``peak_channel_id`` fix, per-unit
electrode + 3D coords), but it deliberately drops the OpenScope-specific
structure that makes these in-vivo sessions useful: the absolute Allen
CCFv3 coordinates + region tokens, the visual-stimulus presentation
tables, and the running-speed behavior series.

:func:`enrich_spikedata` is a thin adapter that adds those back onto an
already-loaded ``SpikeData``, reusing the dependency-light NWB parsing in
:mod:`spikelab.openscope.openscope_nwb` (vendored from the validated
``spinning-up-in-openscope`` pipeline — drift across 6 dandisets is
handled there, do not re-derive it here).

Design:
  * Per-unit CCF + region land in ``neuron_attributes`` as
    ``ccf_x/ccf_y/ccf_z`` (µm, NaN where unregistered), ``region``
    (Allen acronym or ``"unknown"``), and ``peak_channel``.
  * A stimulus event table (one row per stimulus presentation across all
    ``*presentation*`` interval tables) lands in
    ``metadata["stim_table"]`` as a pandas DataFrame, with ``start_ms`` /
    ``stop_ms`` (NWB times are seconds; SpikeData is ms) plus the visual
    columns, ``block``, and a derived ``oddball`` label. The
    per-presentation onset times go in ``metadata["stim_onsets_ms"]`` so
    ``SpikeData.align_to_events("stim_onsets_ms", ...)`` works directly.
  * The running-speed series lands in ``metadata["running_speed"]`` as
    ``{"t0_ms", "rate_hz", "speed"}`` (uniform grid, artifacts rejected).

Graceful degradation: sessions without absolute CCF (e.g. 001637,
001191 — region/probe-space only) get NaN ``ccf_*`` and whatever region
labels exist, with a logged note; sessions without stimulus or running
get empty/absent entries. Nothing here raises on missing structure.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np

from . import openscope_nwb as onwb

logger = logging.getLogger(__name__)

# Keys written into ``SpikeData.metadata``.
STIM_TABLE_KEY = "stim_table"
STIM_ONSETS_KEY = "stim_onsets_ms"
RUNNING_KEY = "running_speed"
OPENSCOPE_KEY = "openscope"  # provenance / summary sub-dict

# Interval tables whose presentations are not a real visual stimulus we
# want to align to (kept out of the default onset array but still listed
# in the stim table for completeness).
_NON_VISUAL_STIM_NAMES = {"spontaneous"}


def _open_nwb(nwb_or_path):
    """Yield ``(nwb, io_or_None)``. Accepts an open pynwb ``NWBFile`` or a
    path string; the caller closes ``io`` when it is not ``None``."""
    if isinstance(nwb_or_path, (str, bytes)) or hasattr(nwb_or_path, "__fspath__"):
        from pynwb import NWBHDF5IO

        io = NWBHDF5IO(str(nwb_or_path), "r")
        return io.read(), io
    return nwb_or_path, None


def _attach_ccf(sd, nwb) -> dict:
    """Write per-unit CCF + region + peak_channel into neuron_attributes.

    Returns a small summary dict (link method, ccf columns found, finite
    fraction, distinct-coord count, region presence)."""
    coords, regions, method, ccf_cols = onwb.unit_ccf(nwb)
    n = len(nwb.units)

    if sd.N != n:
        logger.warning(
            "openscope: SpikeData N=%d != units table length=%d; CCF is "
            "indexed by units-table row order, so a length mismatch means "
            "the SpikeData was subset/curated before enrichment. Skipping "
            "CCF attachment to avoid misaligning coords to units.",
            sd.N,
            n,
        )
        return {
            "link_method": method,
            "ccf_cols": ccf_cols,
            "ccf_finite_pct": 0.0,
            "ccf_distinct": 0,
            "has_region": False,
            "n_units": n,
            "note": "skipped: N mismatch (enrich before curating)",
        }

    if sd.neuron_attributes is None:
        sd.neuron_attributes = [{} for _ in range(sd.N)]

    # peak channel id per unit (the global electrode row the coords came
    # from) — exposed so callers can cross-reference the electrodes table.
    rows, _ = onwb.unit_electrode_row(nwb)

    finite = np.isfinite(coords).all(axis=1)
    for i in range(sd.N):
        attr = sd.neuron_attributes[i]
        cx, cy, cz = coords[i]
        attr["ccf_x"] = float(cx)
        attr["ccf_y"] = float(cy)
        attr["ccf_z"] = float(cz)
        attr["region"] = regions[i]
        attr["peak_channel"] = int(rows[i]) if rows[i] >= 0 else -1

    distinct = (
        int(len(np.unique(coords[finite], axis=0))) if bool(finite.any()) else 0
    )
    has_region = any(r != "unknown" for r in regions)
    summary = {
        "link_method": method,
        "ccf_cols": ccf_cols,
        "ccf_finite_pct": round(100.0 * float(finite.mean()), 1) if n else 0.0,
        "ccf_distinct": distinct,
        "has_region": has_region,
        "n_units": n,
    }
    if ccf_cols is None:
        note = (
            "no absolute CCF columns on electrodes — coords are NaN; "
            + (
                "region labels present (register to CCF for absolute coords)"
                if has_region
                else "and no region labels"
            )
        )
        summary["note"] = note
        logger.info("openscope: %s", note)
    return summary


def _oddball_labels(stim) -> np.ndarray:
    """Derive a deviant/standard/none label per presentation row.

    Within each (stimulus_name, block) group, the most frequent
    orientation is the *standard*; any rarer orientation is a *deviant*.
    Rows in groups without a usable orientation get ``"none"``. This is
    the data-driven oddball heuristic; sessions that already ship explicit
    oddball tags are not common in the OpenScope ecephys NWB, so the
    rarity rule is the portable fallback.
    """
    n = len(stim)
    labels = np.array(["none"] * n, dtype=object)
    if "orientation" not in stim.columns:
        return labels
    name_col = stim["stimulus_name"] if "stimulus_name" in stim.columns else None
    block_col = stim["block"] if "block" in stim.columns else None
    ori = stim["orientation"].to_numpy()

    # Group rows by (stimulus_name, block); fall back to a single group.
    keys = []
    for i in range(n):
        nm = str(name_col.iloc[i]) if name_col is not None else "_"
        bl = str(block_col.iloc[i]) if block_col is not None else "_"
        keys.append((nm, bl))
    keys = np.array(keys, dtype=object)

    for key in {tuple(k) for k in keys}:
        mask = np.array([tuple(k) == key for k in keys])
        vals = ori[mask]
        finite = vals[np.isfinite(vals.astype(float))] if vals.size else vals
        if finite.size < 2:
            continue
        uniq, counts = np.unique(finite, return_counts=True)
        if len(uniq) < 2:
            continue  # only one orientation -> no deviant/standard contrast
        standard = uniq[int(np.argmax(counts))]
        idx = np.where(mask)[0]
        for j in idx:
            v = ori[j]
            if v is None:
                continue
            try:
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(vf):
                continue  # NaN orientation (e.g. blank sweep) stays "none"
            labels[j] = "standard" if vf == float(standard) else "deviant"
    return labels


def _build_stim_table(nwb):
    """Assemble one stimulus event DataFrame across all ``*presentation*``
    interval tables, in ms. Returns ``(df, onsets_ms)`` or ``(None, None)``."""
    import pandas as pd

    tables = onwb.stim_tables(nwb)  # {name: (n_rows, visual_cols)}
    if not tables:
        return None, None

    frames = []
    for name in tables:
        tbl = nwb.intervals[name]
        df = tbl.to_dataframe()
        if "start_time" not in df.columns:
            continue
        keep = ["start_time", "stop_time"] + [
            c for c in onwb.VISUAL if c in df.columns
        ]
        sub = df[[c for c in keep if c in df.columns]].copy()
        sub.insert(0, "table", name)
        # Strip the OpenScope ``*_presentations`` suffix for a friendly tag.
        sub["stimulus_set"] = name.replace("_presentations", "")
        frames.append(sub)

    if not frames:
        return None, None

    stim = pd.concat(frames, ignore_index=True)
    # NWB interval times are in seconds; SpikeData is in ms.
    stim["start_ms"] = stim["start_time"].astype(float) * 1000.0
    stim["stop_ms"] = stim["stop_time"].astype(float) * 1000.0
    if "stimulus_block" in stim.columns:
        stim["block"] = stim["stimulus_block"]
    stim = stim.sort_values("start_ms", kind="stable").reset_index(drop=True)
    stim["oddball"] = _oddball_labels(stim)

    # Default onset array for align_to_events: drop spontaneous / blank
    # presentations so it is a clean set of visual-stimulus onsets.
    is_visual = np.ones(len(stim), dtype=bool)
    if "stimulus_set" in stim.columns:
        for bad in _NON_VISUAL_STIM_NAMES:
            is_visual &= ~stim["stimulus_set"].astype(str).str.contains(
                bad, case=False, na=False
            )
    onsets = stim.loc[is_visual, "start_ms"].to_numpy(dtype=float)
    return stim, onsets


def _attach_running(sd, nwb, rate_hz: float = 50.0) -> Optional[dict]:
    """Resample the running-speed series and store it in metadata.

    Returns the summary sub-dict, or ``None`` when no running series."""
    mod, iface, ts = onwb.find_running(nwb)
    if ts is None:
        return None
    rr = onwb.resample_running(ts, rate=rate_hz)
    if rr is None:
        return None
    t0_s, speed = rr
    series = {
        "t0_ms": float(t0_s) * 1000.0,
        "rate_hz": float(rate_hz),
        "speed": speed,  # (n, 1) float32, cm/s, uniform grid
        "module": mod,
        "iface": iface,
    }
    sd.metadata[RUNNING_KEY] = series
    return {
        "module": mod,
        "iface": iface,
        "n_samples": int(speed.shape[0]),
        "mean_cm_s": float(np.nanmean(speed)),
    }


# Allen QC columns worth carrying onto units so SpikeLab curation can use
# the precomputed values (e.g. curate_by_snr / curate_by_isi_violations
# check neuron_attributes before recomputing from raw data — which these
# sorted-only NWB files don't ship). Kept verbatim under the NWB names.
_QC_COLUMNS = (
    "snr",
    "isi_violations",
    "firing_rate",
    "presence_ratio",
    "amplitude_cutoff",
    "quality",
    "isolation_distance",
    "l_ratio",
    "d_prime",
    "nn_hit_rate",
    "nn_miss_rate",
)


def _attach_qc_metrics(sd, nwb) -> dict:
    """Copy precomputed Allen QC metrics from the units table into
    neuron_attributes (verbatim under their NWB names). Returns the list
    of columns carried."""
    units = nwb.units
    cols = list(units.colnames)
    present = [c for c in _QC_COLUMNS if c in cols]
    if not present or sd.N != len(units):
        return {"carried": []}
    if sd.neuron_attributes is None:
        sd.neuron_attributes = [{} for _ in range(sd.N)]
    for c in present:
        try:
            vals = np.asarray(units[c][:])
        except Exception:
            continue
        for i in range(sd.N):
            v = vals[i]
            try:
                attr_val = float(v)
            except (TypeError, ValueError):
                attr_val = v
            sd.neuron_attributes[i][c] = attr_val
    return {"carried": present}


def enrich_spikedata(
    sd,
    nwb_or_path: Union[str, "object"],
    *,
    running_rate_hz: float = 50.0,
):
    """Enrich a loaded ``SpikeData`` with OpenScope CCF + stimulus + running.

    Mutates ``sd`` in place and returns it. Idempotent-ish: re-running
    overwrites the OpenScope keys.

    Parameters:
        sd (SpikeData): A ``SpikeData`` loaded from the same OpenScope NWB
            via ``load_spikedata_from_nwb`` (unit order must match the NWB
            units table — do **not** curate/subset before enriching, or
            CCF attachment is skipped to avoid misalignment).
        nwb_or_path (str | NWBFile): Path to the NWB file, or an already-
            open pynwb ``NWBFile``.
        running_rate_hz (float): Uniform resample rate for the running
            series (default 50 Hz).

    Returns:
        sd (SpikeData): The same object, with:
            * ``neuron_attributes[i]`` gaining ``ccf_x/ccf_y/ccf_z``
              (µm, NaN if unregistered), ``region``, ``peak_channel``,
              and any precomputed Allen QC metrics present on the units
              table (``snr``, ``isi_violations``, ``firing_rate``, ... —
              so ``curate_by_snr``/``curate_by_isi_violations`` use the
              stored values instead of needing raw waveforms).
            * ``metadata["stim_table"]``: pandas DataFrame of stimulus
              presentations (``start_ms``/``stop_ms`` + visual cols +
              ``block`` + ``oddball``), or absent if none.
            * ``metadata["stim_onsets_ms"]``: 1D float array of visual
              stimulus onset times in ms (for ``align_to_events``).
            * ``metadata["running_speed"]``: ``{"t0_ms","rate_hz","speed",
              ...}`` or absent if none.
            * ``metadata["openscope"]``: provenance + summary sub-dict.
    """
    nwb, io = _open_nwb(nwb_or_path)
    try:
        summary: dict = {"adapter": "spikelab.openscope", "version": 1}

        has_units = getattr(nwb, "units", None) is not None and len(nwb.units) > 0
        if has_units:
            summary["ccf"] = _attach_ccf(sd, nwb)
            summary["qc"] = _attach_qc_metrics(sd, nwb)
        else:
            summary["ccf"] = {"note": "no units in session"}
            summary["qc"] = {"carried": []}
            logger.info("openscope: no units in session — CCF skipped")

        stim, onsets = _build_stim_table(nwb)
        if stim is not None:
            sd.metadata[STIM_TABLE_KEY] = stim
            sd.metadata[STIM_ONSETS_KEY] = onsets
            summary["stim"] = {
                "n_rows": int(len(stim)),
                "n_onsets": int(len(onsets)),
                "tables": sorted(stim["table"].unique().tolist())
                if "table" in stim.columns
                else [],
                "n_deviant": int((stim["oddball"] == "deviant").sum()),
                "n_standard": int((stim["oddball"] == "standard").sum()),
            }
        else:
            summary["stim"] = {"note": "no '*presentation*' interval tables"}
            logger.info("openscope: no stimulus presentation tables found")

        run = _attach_running(sd, nwb, rate_hz=running_rate_hz)
        if run is not None:
            summary["running"] = run
        else:
            summary["running"] = {"note": "no running-speed series"}
            logger.info("openscope: no running-speed series found")

        sd.metadata[OPENSCOPE_KEY] = summary
        return sd
    finally:
        if io is not None:
            io.close()
