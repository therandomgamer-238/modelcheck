"""Welch ASD and band RMS for vibration channels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from vibekit.io import TimeHistory


@dataclass(frozen=True)
class Spectrum:
    channel: str
    frequency_hz: np.ndarray
    asd: np.ndarray
    sample_rate_hz: float
    nperseg: int
    noverlap: int
    df_hz: float
    unit: str

    @property
    def rms(self) -> float:
        return band_rms(self.frequency_hz, self.asd)


def welch_asd(
    values: np.ndarray,
    sample_rate_hz: float,
    channel: str = "channel",
    unit: str = "unit",
    nperseg: int | None = None,
    noverlap: int | None = None,
) -> Spectrum:
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if values.size < 16:
        raise ValueError("need at least 16 samples for a spectrum")
    if np.any(~np.isfinite(values)):
        raise ValueError(f"{channel} contains NaN or Inf")

    nperseg = nperseg or recommend_nperseg(values.size, sample_rate_hz)
    nperseg = min(int(nperseg), int(values.size))
    if nperseg < 16:
        raise ValueError("nperseg must be at least 16")
    noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if noverlap < 0 or noverlap >= nperseg:
        raise ValueError("noverlap must be in [0, nperseg)")

    frequency_hz, asd = signal.welch(
        values,
        fs=sample_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    return Spectrum(
        channel=channel,
        frequency_hz=frequency_hz,
        asd=asd,
        sample_rate_hz=sample_rate_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        df_hz=float(frequency_hz[1] - frequency_hz[0]) if frequency_hz.size > 1 else float("nan"),
        unit=unit,
    )


def spectra_for_history(
    history: TimeHistory,
    unit: str = "unit",
    nperseg: int | None = None,
    channels: list[str] | None = None,
) -> list[Spectrum]:
    if history.sample_rate_hz is None:
        raise ValueError("sample rate is required before computing a spectrum")
    names = channels or list(history.channels)
    missing = [name for name in names if name not in history.channels]
    if missing:
        raise ValueError(f"unknown channels: {missing}")
    return [
        welch_asd(
            history.channels[name],
            history.sample_rate_hz,
            channel=name,
            unit=unit,
            nperseg=nperseg,
        )
        for name in names
    ]


def band_rms(
    frequency_hz: np.ndarray,
    asd: np.ndarray,
    fmin_hz: float | None = None,
    fmax_hz: float | None = None,
) -> float:
    mask = np.ones(frequency_hz.shape, dtype=bool)
    if fmin_hz is not None:
        mask &= frequency_hz >= fmin_hz
    if fmax_hz is not None:
        mask &= frequency_hz <= fmax_hz
    if np.count_nonzero(mask) < 2:
        return 0.0
    integral = float(np.trapezoid(asd[mask], frequency_hz[mask]))
    return float(np.sqrt(max(integral, 0.0)))


def recommend_nperseg(n_samples: int, sample_rate_hz: float, target_df_hz: float = 2.0) -> int:
    raw = int(round(sample_rate_hz / target_df_hz))
    nperseg = 1 << max(4, int(np.floor(np.log2(max(raw, 16)))))
    max_seg = 1 << int(np.floor(np.log2(max(n_samples // 4, 16))))
    return int(min(nperseg, max_seg, n_samples))


def interpolate_asd(frequency_hz: np.ndarray, asd: np.ndarray, target_hz: np.ndarray) -> np.ndarray:
    positive = (frequency_hz > 0) & (asd > 0)
    frequency_hz = frequency_hz[positive]
    asd = asd[positive]
    if frequency_hz.size < 2:
        raise ValueError("need at least two positive frequency/ASD points to interpolate")
    log_f = np.log(frequency_hz)
    log_a = np.log(asd)
    log_target = np.log(target_hz)
    return np.exp(np.interp(log_target, log_f, log_a))
