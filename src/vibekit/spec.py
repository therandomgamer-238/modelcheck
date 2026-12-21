"""Compare a measured ASD against a breakpoint spec."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vibekit.io import BreakpointSpec
from vibekit.spectral import Spectrum, band_rms, interpolate_asd


@dataclass(frozen=True)
class SpecComparison:
    channel: str
    passed: bool
    measured_rms: float
    spec_rms: float
    max_ratio: float
    max_ratio_hz: float
    n_bins: int
    n_exceed: int
    tolerance: float
    frequency_hz: np.ndarray
    measured_asd: np.ndarray
    spec_asd: np.ndarray


def spec_asd_on_grid(spec: BreakpointSpec, frequency_hz: np.ndarray) -> np.ndarray:
    inside = (frequency_hz >= spec.frequency_hz[0]) & (frequency_hz <= spec.frequency_hz[-1])
    out = np.full(frequency_hz.shape, np.nan)
    if np.any(inside):
        out[inside] = interpolate_asd(spec.frequency_hz, spec.asd, frequency_hz[inside])
    return out


def compare_to_spec(
    spectrum: Spectrum,
    spec: BreakpointSpec,
    tolerance: float = 0.0,
) -> SpecComparison:
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    spec_asd = spec_asd_on_grid(spec, spectrum.frequency_hz)
    mask = np.isfinite(spec_asd) & (spectrum.frequency_hz > 0)
    if np.count_nonzero(mask) < 2:
        raise ValueError(
            f"{spectrum.channel}: spectrum does not overlap spec "
            f"{spec.frequency_hz[0]:g}-{spec.frequency_hz[-1]:g} Hz"
        )

    frequency_hz = spectrum.frequency_hz[mask]
    measured = spectrum.asd[mask]
    allowed = spec_asd[mask] * (1.0 + tolerance)
    ratio = measured / spec_asd[mask]
    exceed = measured > allowed
    max_index = int(np.argmax(ratio))

    measured_rms = band_rms(frequency_hz, measured)
    spec_rms = band_rms(frequency_hz, spec_asd[mask])
    return SpecComparison(
        channel=spectrum.channel,
        passed=not bool(np.any(exceed)),
        measured_rms=measured_rms,
        spec_rms=spec_rms,
        max_ratio=float(ratio[max_index]),
        max_ratio_hz=float(frequency_hz[max_index]),
        n_bins=int(frequency_hz.size),
        n_exceed=int(np.count_nonzero(exceed)),
        tolerance=tolerance,
        frequency_hz=frequency_hz,
        measured_asd=measured,
        spec_asd=spec_asd[mask],
    )
