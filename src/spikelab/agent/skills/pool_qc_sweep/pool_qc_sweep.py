#!/usr/bin/env python
"""QC sweep across OpenScope/Allen mouse-Neuropixels sessions (pool report).

For each session NWB: load -> enrich with the spikelab.openscope adapter
-> report unit count, CCF/region coverage, stimulus + running presence,
then apply SpikeLab's ``curate_by_*`` filters and report how many units
survive each. One session per READY dandiset is the intended usage
(000253 / 000248 / 000563 / 000690), but it accepts any list of NWB paths.

Curation filters applied (each independently, against the *enriched*
SpikeData):
  * curate_by_min_spikes(min_spikes)
  * curate_by_firing_rate(min_rate_hz)
  * curate_by_isi_violations(max_violation)   [uses Allen 'isi_violations'
                                                carried by the adapter]
  * curate_by_snr(min_snr)                     [uses Allen 'snr' if present]

SNR/ISI filters fall back gracefully: if neither a precomputed metric nor
raw waveforms are available the filter is reported as "n/a (no metric)"
rather than crashing.

Sessions are processed one at a time and released before the next, so the
peak memory is a single session (important on shared unified-memory boxes).

Usage:
    python pool_qc_sweep.py SESSION1.nwb [SESSION2.nwb ...] \
        [--out report.json] [--min-spikes 100] [--min-rate-hz 0.1] \
        [--max-isi 0.5] [--min-snr 1.0]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import warnings

import numpy as np


def _safe_curate(_curate_fn, **kwargs):
    """Run a curate_by_* method, returning (n_passed, note) and never
    raising. ValueError (e.g. SNR with no metric/raw data) -> n/a.

    The bound method is passed as ``_curate_fn`` (leading underscore) so a
    curation kwarg named ``method`` — e.g. curate_by_isi_violations'
    ``method="percent"`` — does not collide with this wrapper's own
    parameter name.
    """
    try:
        sd_out, result = _curate_fn(**kwargs)
        passed = result.get("passed")
        n = int(np.sum(passed)) if passed is not None else int(sd_out.N)
        return n, None
    except ValueError as e:
        return None, f"n/a ({e})"
    except Exception as e:  # pragma: no cover - defensive
        return None, f"error ({type(e).__name__}: {e})"


def sweep_session(
    path,
    *,
    min_spikes=100,
    min_rate_hz=0.1,
    max_isi=0.5,
    min_snr=1.0,
):
    """Load + enrich one session, run the QC filters, return a report dict."""
    from spikelab.data_loaders import load_spikedata_from_nwb
    from spikelab.openscope import enrich_spikedata, OPENSCOPE_KEY

    rep = {"session": os.path.basename(path), "path": path}
    sd = load_spikedata_from_nwb(path)
    enrich_spikedata(sd, path)

    osum = sd.metadata.get(OPENSCOPE_KEY, {})
    rep["n_units"] = int(sd.N)
    rep["openscope"] = osum

    # CCF / region coverage straight off neuron_attributes.
    coords = np.array(
        [
            [a.get("ccf_x", np.nan), a.get("ccf_y", np.nan), a.get("ccf_z", np.nan)]
            for a in (sd.neuron_attributes or [])
        ],
        dtype=float,
    )
    finite = np.isfinite(coords).all(axis=1) if coords.size else np.array([])
    regions = sd.get_neuron_attribute("region")
    rep["ccf_finite_units"] = int(finite.sum()) if finite.size else 0
    rep["ccf_distinct_coords"] = (
        int(len(np.unique(coords[finite], axis=0))) if bool(np.any(finite)) else 0
    )
    rep["n_regions"] = len(set(r for r in regions if r and r != "unknown"))
    rep["has_stim"] = "stim_table" in sd.metadata
    rep["has_running"] = "running_speed" in sd.metadata

    # QC filters (each independent, against the full enriched SpikeData).
    qc = {}
    n, note = _safe_curate(sd.curate_by_min_spikes, min_spikes=min_spikes)
    qc["min_spikes"] = {"threshold": min_spikes, "passed": n, "note": note}
    n, note = _safe_curate(sd.curate_by_firing_rate, min_rate_hz=min_rate_hz)
    qc["firing_rate"] = {"threshold_hz": min_rate_hz, "passed": n, "note": note}
    n, note = _safe_curate(
        sd.curate_by_isi_violations, max_violation=max_isi, method="percent"
    )
    qc["isi_violations"] = {"max": max_isi, "passed": n, "note": note}
    n, note = _safe_curate(sd.curate_by_snr, min_snr=min_snr)
    qc["snr"] = {"min": min_snr, "passed": n, "note": note}
    rep["qc"] = qc

    # Release the big object before the next session.
    del sd
    gc.collect()
    return rep


def _print_report(reports):
    print("\n=== pool_qc_sweep report ===")
    for r in reports:
        if "error" in r:
            print(f"\n[{r['session']}]  ERROR: {r['error']}")
            continue
        print(f"\n[{r['session']}]  N={r['n_units']}")
        cc = r.get("openscope", {}).get("ccf", {})
        print(
            f"  CCF: link={cc.get('link_method')} cols={cc.get('ccf_cols')} "
            f"finite={r['ccf_finite_units']}/{r['n_units']} "
            f"distinct={r['ccf_distinct_coords']} regions={r['n_regions']}"
            + (f"  note={cc['note']}" if cc.get("note") else "")
        )
        print(f"  stim={r['has_stim']}  running={r['has_running']}")
        for name, d in r["qc"].items():
            passed = d["passed"]
            line = f"  curate_by_{name}: "
            if passed is None:
                line += d["note"]
            else:
                line += f"{passed}/{r['n_units']} units pass"
            print(line)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions", nargs="+", help="One or more OpenScope NWB paths")
    p.add_argument("--out", default=None, help="Write the full report as JSON here")
    p.add_argument("--min-spikes", type=int, default=100)
    p.add_argument("--min-rate-hz", type=float, default=0.1)
    p.add_argument("--max-isi", type=float, default=0.5)
    p.add_argument("--min-snr", type=float, default=1.0)
    args = p.parse_args(argv)

    reports = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in args.sessions:
            try:
                reports.append(
                    sweep_session(
                        path,
                        min_spikes=args.min_spikes,
                        min_rate_hz=args.min_rate_hz,
                        max_isi=args.max_isi,
                        min_snr=args.min_snr,
                    )
                )
            except Exception as e:
                reports.append(
                    {"session": os.path.basename(path), "error": f"{type(e).__name__}: {e}"}
                )

    _print_report(reports)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(reports, f, indent=2, default=str)
        print(f"\nwrote {args.out}")
    return reports


if __name__ == "__main__":
    main()
