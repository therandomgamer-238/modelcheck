"""Synthetic vibration records for examples and tests."""

from __future__ import annotations

import numpy as np

from vibekit.io import BreakpointSpec
from vibekit.spectral import interpolate_asd


def shaped_noise(
    sample_rate_hz: float,
    duration_s: float,
    spec: BreakpointSpec,
    seed: int = 0,
    rms_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = int(round(sample_rate_hz * duration_s))
    if n_samples < 16:
        raise ValueError("duration is too short")

    rng = np.random.default_rng(seed)
    frequency_hz = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    asd = np.zeros_like(frequency_hz)
    band = (frequency_hz >= spec.frequency_hz[0]) & (frequency_hz <= spec.frequency_hz[-1])
    asd[band] = interpolate_asd(spec.frequency_hz, spec.asd, frequency_hz[band])

    df = sample_rate_hz / n_samples
    amplitude = np.sqrt(np.maximum(asd, 0.0) * df)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=frequency_hz.size)
    spectrum = amplitude * np.exp(1j * phase)
    spectrum[0] = 0.0
    if n_samples % 2 == 0:
        spectrum[-1] = spectrum[-1].real

    values = np.fft.irfft(spectrum, n=n_samples)
    current = float(np.sqrt(np.mean(values**2)))
    target = _spec_rms(spec) * rms_scale
    if current > 0:
        values *= target / current
    time_s = np.arange(n_samples) / sample_rate_hz
    return time_s, values


def clip_signal(values: np.ndarray, full_scale: float) -> np.ndarray:
    return np.clip(values, -full_scale, full_scale)


def _spec_rms(spec: BreakpointSpec) -> float:
    return float(np.sqrt(np.trapezoid(spec.asd, spec.frequency_hz)))
