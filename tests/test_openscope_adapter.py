"""Tests for the spikelab.openscope adapter (enrich_spikedata).

Uses small synthetic pynwb fixtures that mirror the OpenScope ecephys NWB
conventions the adapter targets:

  * units linked to electrodes by scalar ``peak_channel_id`` (electrode
    *id*, sparse non-contiguous),
  * an electrodes table with absolute Allen CCF ``x/y/z`` (um) + region
    ``location``,
  * a ``*_presentations`` stimulus interval table with orientation +
    block (for the oddball rarity contrast),
  * a running-speed processing module.

A second fixture omits the CCF coords (region-only) to cover graceful
degradation (the 001637/001191 case).
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    import pynwb  # noqa: F401
    import pandas  # noqa: F401

    _HAVE_DEPS = True
except Exception:  # pragma: no cover
    _HAVE_DEPS = False

skip_no_deps = pytest.mark.skipif(
    not _HAVE_DEPS, reason="pynwb / pandas not installed"
)


def _write_openscope_fixture(path, *, with_ccf=True, with_stim=True, with_running=True):
    """Minimal OpenScope-style ecephys NWB fixture.

    Electrodes use sparse ids (0, 1000, 2000) at rows (0, 1, 2). Units
    link via ``peak_channel_id`` to ids 2000 / 1000 / 2000.
    """
    from datetime import datetime, timezone

    from pynwb import NWBFile, NWBHDF5IO, TimeSeries
    from pynwb.file import Subject
    from pynwb.epoch import TimeIntervals

    nwb = NWBFile(
        session_description="openscope fixture",
        identifier="fixture-openscope-001",
        session_start_time=datetime(2026, 6, 24, 12, 0, 0, tzinfo=timezone.utc),
    )
    nwb.subject = Subject(subject_id="m_os", species="Mus musculus")
    device = nwb.create_device(name="probeA")
    eg = nwb.create_electrode_group(
        name="probeA", description="d", location="VISp", device=device
    )
    regions = ["VISp", "CA1", "LGd"]
    coords = [(7000.0, 2000.0, 6000.0), (7500.0, 2500.0, 6500.0), (8000.0, 3000.0, 7000.0)]
    elec_ids = [0, 1000, 2000]
    for eid, reg, (x, y, z) in zip(elec_ids, regions, coords):
        kw = dict(id=eid, location=reg, group=eg)
        if with_ccf:
            kw.update(x=x, y=y, z=z)
        else:
            # region-only: no absolute CCF -> coords default to NaN
            kw.update(x=np.nan, y=np.nan, z=np.nan)
        nwb.add_electrode(**kw)

    nwb.add_unit_column(name="peak_channel_id", description="peak electrode id")
    nwb.add_unit_column(name="snr", description="signal to noise")
    nwb.add_unit_column(name="isi_violations", description="isi violation frac")
    peak_ids = [2000, 1000, 2000]
    snrs = [4.0, 0.5, 6.0]
    isis = [0.001, 0.2, 0.0]
    for pid, snr, isi in zip(peak_ids, snrs, isis):
        nwb.add_unit(
            spike_times=list(np.linspace(0.05, 9.5, 50)),
            peak_channel_id=pid,
            snr=snr,
            isi_violations=isi,
        )

    if with_stim:
        stim = TimeIntervals(
            name="init_grating_presentations", description="gratings"
        )
        stim.add_column(name="orientation", description="deg")
        stim.add_column(name="stimulus_name", description="name")
        stim.add_column(name="stimulus_block", description="block")
        # Block 1: orientation 135 frequent (standard), 45 rare (deviant).
        oris = [135.0] * 6 + [45.0] * 2
        for i, ori in enumerate(oris):
            t0 = 1.0 + i * 0.5
            stim.add_interval(
                start_time=t0,
                stop_time=t0 + 0.25,
                orientation=ori,
                stimulus_name="init_grating",
                stimulus_block=1.0,
            )
        nwb.add_time_intervals(stim)

    if with_running:
        # Mirror the real OpenScope layout: a processing module whose name
        # contains "run", holding a TimeSeries whose data_interface key is
        # "running_speed" (what find_running scans for).
        speed = TimeSeries(
            name="running_speed",
            data=np.linspace(0.0, 20.0, 200).astype(float),
            timestamps=np.linspace(0.0, 9.95, 200).astype(float),
            unit="cm/s",
        )
        mod = nwb.create_processing_module(name="running", description="running")
        mod.add(speed)

    with NWBHDF5IO(path, mode="w") as io:
        io.write(nwb)


@skip_no_deps
class TestEnrichSpikedata:
    def _load_and_enrich(self, path):
        from spikelab.data_loaders import load_spikedata_from_nwb
        from spikelab.openscope import enrich_spikedata

        sd = load_spikedata_from_nwb(path)
        return enrich_spikedata(sd, path)

    def test_ccf_populated_and_per_unit(self, tmp_path):
        path = str(tmp_path / "os.nwb")
        _write_openscope_fixture(path)
        sd = self._load_and_enrich(path)

        assert sd.N == 3
        cx = sd.get_neuron_attribute("ccf_x")
        regions = sd.get_neuron_attribute("region")
        # unit 0 -> id 2000 (LGd), unit 1 -> id 1000 (CA1), unit 2 -> id 2000 (LGd)
        assert cx[0] == pytest.approx(8000.0)
        assert cx[1] == pytest.approx(7500.0)
        assert cx[2] == pytest.approx(8000.0)
        assert regions == ["LGd", "CA1", "LGd"]
        # peak_channel resolves to a global electrode row (>= 0)
        assert all(p >= 0 for p in sd.get_neuron_attribute("peak_channel"))

    def test_qc_metrics_carried(self, tmp_path):
        path = str(tmp_path / "os.nwb")
        _write_openscope_fixture(path)
        sd = self._load_and_enrich(path)
        assert sd.get_neuron_attribute("snr") == [4.0, 0.5, 6.0]
        # curate_by_snr uses the carried metric (no raw waveforms present).
        kept, result = sd.curate_by_snr(min_snr=1.0)
        assert int(result["passed"].sum()) == 2  # the 0.5-SNR unit is dropped

    def test_stim_table_and_oddball(self, tmp_path):
        path = str(tmp_path / "os.nwb")
        _write_openscope_fixture(path)
        sd = self._load_and_enrich(path)

        assert "stim_table" in sd.metadata
        stim = sd.metadata["stim_table"]
        assert len(stim) == 8
        # ms conversion: first onset at 1.0 s -> 1000 ms
        assert stim["start_ms"].min() == pytest.approx(1000.0)
        counts = stim["oddball"].value_counts().to_dict()
        assert counts.get("standard") == 6  # 135 deg is frequent
        assert counts.get("deviant") == 2  # 45 deg is rare
        assert len(sd.metadata["stim_onsets_ms"]) == 8

    def test_running_attached(self, tmp_path):
        path = str(tmp_path / "os.nwb")
        _write_openscope_fixture(path)
        sd = self._load_and_enrich(path)
        assert "running_speed" in sd.metadata
        r = sd.metadata["running_speed"]
        assert r["speed"].shape[0] > 0
        assert r["rate_hz"] == 50.0

    def test_align_to_events_with_onsets(self, tmp_path):
        path = str(tmp_path / "os.nwb")
        _write_openscope_fixture(path)
        sd = self._load_and_enrich(path)
        stack = sd.align_to_events("stim_onsets_ms", pre_ms=20, post_ms=100)
        assert len(stack) > 0

    def test_no_ccf_degrades_gracefully(self, tmp_path):
        """Region-only fixture (the 001637/001191 case): no crash, NaN
        coords, region labels kept, a note recorded."""
        path = str(tmp_path / "noccf.nwb")
        _write_openscope_fixture(path, with_ccf=False)
        sd = self._load_and_enrich(path)  # must not raise

        cx = np.array(sd.get_neuron_attribute("ccf_x"), dtype=float)
        assert np.isnan(cx).all()  # no absolute CCF
        regions = sd.get_neuron_attribute("region")
        assert set(regions) <= {"LGd", "CA1", "VISp"}  # region labels survive
        cc = sd.metadata["openscope"]["ccf"]
        assert cc["ccf_cols"] is None
        assert "note" in cc

    def test_missing_stim_and_running_no_crash(self, tmp_path):
        path = str(tmp_path / "bare.nwb")
        _write_openscope_fixture(path, with_stim=False, with_running=False)
        sd = self._load_and_enrich(path)
        assert "stim_table" not in sd.metadata
        assert "running_speed" not in sd.metadata
        osum = sd.metadata["openscope"]
        assert "note" in osum["stim"]
        assert "note" in osum["running"]
