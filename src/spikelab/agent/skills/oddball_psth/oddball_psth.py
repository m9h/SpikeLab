#!/usr/bin/env python
"""Deviant-vs-standard population PSTH for an OpenScope mouse-Neuropixels session.

Loads an OpenScope ecephys NWB into a SpikeData, enriches it with the
spikelab.openscope adapter (CCF + stimulus event table + running), then
aligns the population to the deviant and standard stimulus onsets and
plots the two population PSTHs on shared axes.

The "oddball" label is the data-driven rarity contrast the adapter
derives: within each (stimulus_name, block) group the most frequent
orientation is the *standard* and rarer orientations are *deviants*
(see spikelab.openscope.adapter._oddball_labels).

Usage:
    python oddball_psth.py SESSION.nwb [--out DIR] [--pre-ms 50]
        [--post-ms 250] [--bin-ms 10] [--stimulus-set init_grating]

All spike times are in milliseconds (SpikeLab convention).
"""

from __future__ import annotations

import argparse
import os
import warnings

import numpy as np


def _style_axes(ax):
    """Remove top/right spines, outward ticks (analysis-implementer defaults)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def population_psth(sd, onsets_ms, *, pre_ms, post_ms, bin_ms):
    """Mean firing rate (Hz) across units and trials, per time bin.

    Returns ``(t_ms, rate_hz, n_trials)``. ``t_ms`` is the bin-center time
    relative to stimulus onset (negative = before onset).
    """
    stack = sd.align_to_events(np.asarray(onsets_ms, float), pre_ms, post_ms)
    raster = stack.to_raster_array(bin_size=bin_ms)  # (N, T, S) spike counts
    n_trials = raster.shape[2]
    # spikes/bin -> Hz: divide by bin width in seconds; mean over units & trials.
    rate_hz = raster.mean(axis=(0, 2)) / (bin_ms / 1000.0)
    n_bins = raster.shape[1]
    t_ms = -pre_ms + (np.arange(n_bins) + 0.5) * bin_ms
    return t_ms, rate_hz, n_trials


def run(
    session,
    out_dir="oddball_psth_out",
    pre_ms=50.0,
    post_ms=250.0,
    bin_ms=10.0,
    stimulus_set=None,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spikelab.data_loaders import load_spikedata_from_nwb
    from spikelab.openscope import enrich_spikedata

    os.makedirs(out_dir, exist_ok=True)

    sd = load_spikedata_from_nwb(session)
    enrich_spikedata(sd, session)

    if "stim_table" not in sd.metadata:
        raise SystemExit(
            f"{session}: no stimulus presentation tables — cannot build an "
            "oddball PSTH. (This session may be behavior/optogenetics-only.)"
        )
    stim = sd.metadata["stim_table"]
    if stimulus_set is not None and "stimulus_set" in stim.columns:
        stim = stim[
            stim["stimulus_set"].astype(str).str.contains(
                stimulus_set, case=False, na=False
            )
        ]

    dev = stim.loc[stim["oddball"] == "deviant", "start_ms"].to_numpy(float)
    std = stim.loc[stim["oddball"] == "standard", "start_ms"].to_numpy(float)
    if dev.size == 0 or std.size == 0:
        raise SystemExit(
            f"{session}: need both deviant ({dev.size}) and standard "
            f"({std.size}) presentations for the contrast. "
            "Try a different --stimulus-set (e.g. init_grating)."
        )

    t_ms, rate_dev, n_dev = population_psth(
        sd, dev, pre_ms=pre_ms, post_ms=post_ms, bin_ms=bin_ms
    )
    _, rate_std, n_std = population_psth(
        sd, std, pre_ms=pre_ms, post_ms=post_ms, bin_ms=bin_ms
    )

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(t_ms, rate_std, color="0.4", label=f"standard (n={n_std})")
    ax.plot(t_ms, rate_dev, color="C3", label=f"deviant (n={n_dev})")
    ax.axvline(0.0, color="0.7", lw=0.8, ls="--")
    ax.set_xlabel("Time from stimulus onset (ms)")
    ax.set_ylabel("Population firing rate (Hz)")
    leg = ax.legend(frameon=False, loc="upper right")
    _style_axes(ax)
    fig.tight_layout()

    base = os.path.splitext(os.path.basename(session))[0]
    fig_path = os.path.join(out_dir, f"{base}_oddball_psth.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "session": session,
        "n_units": int(sd.N),
        "n_deviant": int(n_dev),
        "n_standard": int(n_std),
        "deviant_peak_hz": round(float(rate_dev.max()), 3),
        "standard_peak_hz": round(float(rate_std.max()), 3),
        "figure": fig_path,
    }
    print("oddball_psth summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", help="Path to an OpenScope ecephys NWB file")
    p.add_argument("--out", default="oddball_psth_out", help="Output directory")
    p.add_argument("--pre-ms", type=float, default=50.0)
    p.add_argument("--post-ms", type=float, default=250.0)
    p.add_argument("--bin-ms", type=float, default=10.0)
    p.add_argument(
        "--stimulus-set",
        default=None,
        help="Restrict to a stimulus set substring (e.g. init_grating)",
    )
    args = p.parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(
            args.session,
            out_dir=args.out,
            pre_ms=args.pre_ms,
            post_ms=args.post_ms,
            bin_ms=args.bin_ms,
            stimulus_set=args.stimulus_set,
        )


if __name__ == "__main__":
    main()
