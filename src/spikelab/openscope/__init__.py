"""OpenScope/Allen mouse-Neuropixels adapter for SpikeLab.

A thin, fork-local adapter that enriches a ``SpikeData`` loaded from an
OpenScope ecephys NWB with the things SpikeLab's generic loader drops:
per-unit Allen CCFv3 coordinates + region, the visual-stimulus event
table, and the running-speed series. See :func:`enrich_spikedata`.

The dependency-light NWB parsing in :mod:`spikelab.openscope.openscope_nwb`
is vendored verbatim from the validated ``spinning-up-in-openscope``
brainsets pipeline and handles convention/column drift across dandisets.
"""

from .adapter import (
    enrich_spikedata,
    OPENSCOPE_KEY,
    RUNNING_KEY,
    STIM_ONSETS_KEY,
    STIM_TABLE_KEY,
)

__all__ = [
    "enrich_spikedata",
    "OPENSCOPE_KEY",
    "RUNNING_KEY",
    "STIM_ONSETS_KEY",
    "STIM_TABLE_KEY",
]
