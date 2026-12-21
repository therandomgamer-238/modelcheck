"""Sanity checks that should run before a reduction is trusted."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vibekit.io import TimeHistory


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    message: str


@dataclass
class ChannelPreflight:
    name: str
    n_samples: int
    duration_s: float | None
    mean: float
    rms: float
    peak: float
    crest_factor: float
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.findings)


@dataclass
class PreflightReport:
    path: str
    sample_rate_hz: float | None
    nyquist_hz: float | None
    channels: list[ChannelPreflight]
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        channel_ok = all(channel.ok for channel in self.channels)
        return channel_ok and not any(item.severity == "error" for item in self.findings)


def run_preflight(
    history: TimeHistory,
    full_scale: float | None = None,
    stuck_samples: int = 8,
) -> PreflightReport:
    report = PreflightReport(
        path=str(history.path),
        sample_rate_hz=history.sample_rate_hz,
        nyquist_hz=None if history.sample_rate_hz is None else history.sample_rate_hz / 2.0,
        channels=[],
    )

    if history.sample_rate_hz is None:
        report.findings.append(
            Finding(
                "error",
                "missing_fs",
                "Sample rate is unknown. Add a time column or pass --fs.",
            )
        )
    elif history.sample_rate_hz <= 0:
        report.findings.append(Finding("error", "bad_fs", "Sample rate must be positive."))

    if history.time_s is not None:
        report.findings.extend(_check_time(history.time_s, history.sample_rate_hz))

    for name, values in history.channels.items():
        report.channels.append(
            _check_channel(
                name,
                values,
                history.sample_rate_hz,
                full_scale=full_scale,
                stuck_samples=stuck_samples,
            )
        )
    return report


def _check_time(time_s: np.ndarray, sample_rate_hz: float | None) -> list[Finding]:
    findings: list[Finding] = []
    if np.any(~np.isfinite(time_s)):
        findings.append(Finding("error", "time_nan", "Time column contains NaN or Inf."))
        return findings
    dt = np.diff(time_s)
    if np.any(dt <= 0):
        findings.append(Finding("error", "time_order", "Time column is not strictly increasing."))
        return findings
    if sample_rate_hz:
        expected = 1.0 / sample_rate_hz
        gap = dt > 1.5 * expected
        if np.any(gap):
            findings.append(
                Finding(
                    "error",
                    "time_gap",
                    f"{int(np.count_nonzero(gap))} sample gaps are larger than 1.5 / fs.",
                )
            )
        jitter = np.max(np.abs(dt - expected)) / expected
        if jitter > 0.05:
            findings.append(
                Finding(
                    "warning",
                    "time_jitter",
                    f"Sample interval varies by {jitter:.1%} from 1/fs.",
                )
            )
    return findings


def _check_channel(
    name: str,
    values: np.ndarray,
    sample_rate_hz: float | None,
    full_scale: float | None,
    stuck_samples: int,
) -> ChannelPreflight:
    finite = values[np.isfinite(values)]
    n_samples = int(values.size)
    duration_s = None if sample_rate_hz in (None, 0) else n_samples / sample_rate_hz
    mean = float(np.mean(finite)) if finite.size else float("nan")
    rms = float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan")
    peak = float(np.max(np.abs(finite))) if finite.size else float("nan")
    crest = float(peak / rms) if finite.size and rms > 0 else float("nan")

    channel = ChannelPreflight(
        name=name,
        n_samples=n_samples,
        duration_s=duration_s,
        mean=mean,
        rms=rms,
        peak=peak,
        crest_factor=crest,
    )

    if n_samples < 16:
        channel.findings.append(Finding("error", "too_short", "Need at least 16 samples."))
    if finite.size != n_samples:
        channel.findings.append(
            Finding("error", "nan", f"{n_samples - finite.size} samples are NaN or Inf.")
        )
        return channel
    if rms == 0:
        channel.findings.append(Finding("error", "flatline", "Channel RMS is zero."))
        return channel

    if abs(mean) > 0.1 * rms:
        channel.findings.append(
            Finding(
                "warning",
                "dc_offset",
                f"Mean is {mean:.4g}, more than 10% of RMS ({rms:.4g}).",
            )
        )

    clip_level = full_scale if full_scale is not None else peak
    clipped = np.abs(values) >= 0.999 * clip_level
    clip_fraction = float(np.mean(clipped))
    if full_scale is not None and clip_fraction > 0:
        channel.findings.append(
            Finding(
                "error" if clip_fraction > 0.001 else "warning",
                "clipping",
                f"{clip_fraction:.2%} of samples sit at or above 99.9% of full scale.",
            )
        )
    elif _has_rail_plateau(values, peak):
        channel.findings.append(
            Finding(
                "warning",
                "possible_clipping",
                "Repeated peak values look like a clipped rail. Pass --full-scale if the DAQ range is known.",
            )
        )

    stuck = _longest_stuck_run(values)
    if stuck >= stuck_samples:
        channel.findings.append(
            Finding(
                "warning",
                "stuck",
                f"Longest repeated-sample run is {stuck} samples.",
            )
        )

    if crest > 8:
        channel.findings.append(
            Finding(
                "warning",
                "high_crest",
                f"Crest factor is {crest:.2f}. Check for spikes or dropouts.",
            )
        )

    if duration_s is not None and duration_s < 1.0:
        channel.findings.append(
            Finding("warning", "short_record", f"Record is only {duration_s:.3g} s.")
        )
    return channel


def _has_rail_plateau(values: np.ndarray, peak: float) -> bool:
    if peak <= 0:
        return False
    rails = np.abs(values) >= 0.999 * peak
    if np.count_nonzero(rails) < 6:
        return False
    return _longest_true_run(rails) >= 3


def _longest_stuck_run(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    longest = 1
    current = 1
    for index in range(1, values.size):
        if values[index] == values[index - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def _longest_true_run(mask: np.ndarray) -> int:
    longest = 0
    current = 0
    for flag in mask:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest
