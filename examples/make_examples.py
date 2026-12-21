"""Write the example time histories and breakpoint spec."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vibekit.io import BreakpointSpec, write_csv
from vibekit.synth import clip_signal, shaped_noise

ROOT = Path(__file__).resolve().parent
FS = 2048.0
DURATION_S = 8.0


def main() -> None:
    spec = BreakpointSpec(
        path=ROOT / "random_spec.csv",
        frequency_hz=np.array([20.0, 80.0, 350.0, 1000.0]),
        asd=np.array([0.01, 0.04, 0.04, 0.01]),
        unit="g^2/Hz",
    )
    write_csv(
        spec.path,
        ["frequency_hz", "asd"],
        [[f"{freq:.8g}", f"{asd:.8g}"] for freq, asd in zip(spec.frequency_hz, spec.asd, strict=True)],
    )

    time_s, under = shaped_noise(FS, DURATION_S, spec, seed=7, rms_scale=0.65)
    _, over = shaped_noise(FS, DURATION_S, spec, seed=11, rms_scale=1.35)
    clipped = clip_signal(under * 1.8, full_scale=1.5)

    _write_history(ROOT / "runs" / "under_spec.csv", time_s, under)
    _write_history(ROOT / "runs" / "over_spec.csv", time_s, over)
    _write_history(ROOT / "runs" / "clipped.csv", time_s, clipped)


def _write_history(path: Path, time_s: np.ndarray, accel_g: np.ndarray) -> None:
    write_csv(
        path,
        ["time_s", "accel_g"],
        [[f"{t:.12g}", f"{a:.12g}"] for t, a in zip(time_s, accel_g, strict=True)],
    )


if __name__ == "__main__":
    main()
