from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibekit.cli import main
from vibekit.io import BreakpointSpec, load_history, load_spec, write_csv
from vibekit.preflight import run_preflight
from vibekit.spec import compare_to_spec
from vibekit.spectral import band_rms, welch_asd
from vibekit.synth import clip_signal, shaped_noise


def _spec() -> BreakpointSpec:
    return BreakpointSpec(
        path=Path("spec.csv"),
        frequency_hz=np.array([20.0, 80.0, 350.0, 1000.0]),
        asd=np.array([0.01, 0.04, 0.04, 0.01]),
        unit="g^2/Hz",
    )


def test_band_rms_flat_asd() -> None:
    frequency = np.array([10.0, 20.0, 30.0])
    asd = np.array([0.5, 0.5, 0.5])
    assert band_rms(frequency, asd) == pytest.approx(np.sqrt(10.0), rel=1e-12)


def test_welch_rms_tracks_time_rms() -> None:
    spec = _spec()
    _, values = shaped_noise(2048.0, 8.0, spec, seed=3, rms_scale=1.0)
    spectrum = welch_asd(values, 2048.0, channel="accel_g", unit="g")
    time_rms = float(np.sqrt(np.mean(values**2)))
    assert spectrum.rms == pytest.approx(time_rms, rel=0.08)


def test_preflight_flags_nan_and_clipping(tmp_path: Path) -> None:
    spec = _spec()
    time_s, values = shaped_noise(2048.0, 2.0, spec, seed=1, rms_scale=0.7)
    clipped = clip_signal(values * 3.0, full_scale=1.0)
    path = tmp_path / "clipped.csv"
    write_csv(
        path,
        ["time_s", "accel_g"],
        [[f"{t:.8g}", f"{a:.8g}"] for t, a in zip(time_s, clipped, strict=True)],
    )
    history = load_history(path)
    report = run_preflight(history, full_scale=1.0)
    codes = {finding.code for channel in report.channels for finding in channel.findings}
    assert "clipping" in codes
    assert report.ok is False

    bad = tmp_path / "nan.csv"
    write_csv(bad, ["time_s", "accel_g"], [["0", "0.1"], ["0.1", "nan"], ["0.2", "0.0"]])
    nan_report = run_preflight(load_history(bad, sample_rate_hz=10.0))
    nan_codes = {finding.code for channel in nan_report.channels for finding in channel.findings}
    assert "nan" in nan_codes


def test_compare_detects_over_spec() -> None:
    spec = _spec()
    _, under = shaped_noise(2048.0, 8.0, spec, seed=7, rms_scale=0.55)
    _, over = shaped_noise(2048.0, 8.0, spec, seed=11, rms_scale=1.4)
    under_cmp = compare_to_spec(welch_asd(under, 2048.0, unit="g"), spec, tolerance=0.35)
    over_cmp = compare_to_spec(welch_asd(over, 2048.0, unit="g"), spec, tolerance=0.0)
    assert under_cmp.measured_rms < under_cmp.spec_rms
    assert over_cmp.passed is False
    assert over_cmp.max_ratio > 1.0


def test_cli_batch(tmp_path: Path) -> None:
    spec = _spec()
    spec_path = tmp_path / "spec.csv"
    write_csv(
        spec_path,
        ["frequency_hz", "asd"],
        [[freq, asd] for freq, asd in zip(spec.frequency_hz, spec.asd, strict=True)],
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    time_s, under = shaped_noise(2048.0, 4.0, spec, seed=4, rms_scale=0.6)
    write_csv(
        runs / "under.csv",
        ["time_s", "accel_g"],
        [[t, a] for t, a in zip(time_s, under, strict=True)],
    )
    out = tmp_path / "batch.csv"
    code = main(
        [
            "batch",
            str(runs),
            "--unit",
            "g",
            "--spec",
            str(spec_path),
            "--tolerance",
            "0.5",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    loaded = load_spec(spec_path)
    assert loaded.frequency_hz[0] == 20.0
    text = out.read_text()
    assert "under.csv" in text
    assert "PASS" in text
