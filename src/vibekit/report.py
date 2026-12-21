"""Text and table reports for CLI output."""

from __future__ import annotations

from vibekit.preflight import PreflightReport
from vibekit.spec import SpecComparison
from vibekit.spectral import Spectrum


def format_preflight(report: PreflightReport, unit: str) -> str:
    lines = [
        f"file: {report.path}",
        f"sample_rate_hz: {_fmt(report.sample_rate_hz)}",
        f"nyquist_hz: {_fmt(report.nyquist_hz)}",
        f"status: {'PASS' if report.ok else 'FAIL'}",
    ]
    for finding in report.findings:
        lines.append(f"{finding.severity}: {finding.code}: {finding.message}")
    for channel in report.channels:
        lines.append("")
        lines.append(f"channel: {channel.name}")
        lines.append(f"  samples: {channel.n_samples}")
        lines.append(f"  duration_s: {_fmt(channel.duration_s)}")
        lines.append(f"  mean_{unit}: {_fmt(channel.mean)}")
        lines.append(f"  rms_{unit}: {_fmt(channel.rms)}")
        lines.append(f"  peak_{unit}: {_fmt(channel.peak)}")
        lines.append(f"  crest_factor: {_fmt(channel.crest_factor)}")
        lines.append(f"  status: {'PASS' if channel.ok else 'FAIL'}")
        for finding in channel.findings:
            lines.append(f"  {finding.severity}: {finding.code}: {finding.message}")
    return "\n".join(lines) + "\n"


def format_spectra(spectra: list[Spectrum]) -> str:
    lines = ["channel,df_hz,nperseg,rms,unit,rms_unit"]
    for spectrum in spectra:
        lines.append(
            ",".join(
                [
                    spectrum.channel,
                    _fmt(spectrum.df_hz),
                    str(spectrum.nperseg),
                    _fmt(spectrum.rms),
                    f"{spectrum.unit}^2/Hz",
                    spectrum.unit,
                ]
            )
        )
    return "\n".join(lines) + "\n"


def format_comparisons(comparisons: list[SpecComparison], unit: str) -> str:
    lines = [
        f"channel,status,measured_rms_{unit},spec_rms_{unit},max_ratio,max_ratio_hz,n_exceed,n_bins"
    ]
    for item in comparisons:
        lines.append(
            ",".join(
                [
                    item.channel,
                    "PASS" if item.passed else "FAIL",
                    _fmt(item.measured_rms),
                    _fmt(item.spec_rms),
                    _fmt(item.max_ratio),
                    _fmt(item.max_ratio_hz),
                    str(item.n_exceed),
                    str(item.n_bins),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"
