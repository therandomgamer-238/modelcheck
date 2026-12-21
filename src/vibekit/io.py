"""CSV readers for time histories and breakpoint specs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TIME_NAMES = {"time", "t", "time_s", "seconds", "sec"}


@dataclass(frozen=True)
class TimeHistory:
    path: Path
    time_s: np.ndarray | None
    channels: dict[str, np.ndarray]
    sample_rate_hz: float | None

    @property
    def n_samples(self) -> int:
        first = next(iter(self.channels.values()))
        return int(first.size)


@dataclass(frozen=True)
class BreakpointSpec:
    path: Path
    frequency_hz: np.ndarray
    asd: np.ndarray
    unit: str


def load_history(
    path: str | Path,
    sample_rate_hz: float | None = None,
    time_column: str | None = None,
) -> TimeHistory:
    path = Path(path)
    header, rows = _read_csv(path)
    if not rows:
        raise ValueError(f"{path} has no data rows")

    columns = _columns_from_rows(header, rows)
    time_name = _resolve_time_column(header, time_column)
    time_s = None
    channel_names = list(columns)

    if time_name is not None:
        time_s = columns[time_name]
        channel_names = [name for name in header if name != time_name]
        inferred = _sample_rate_from_time(time_s)
        if sample_rate_hz is None:
            sample_rate_hz = inferred
        elif inferred is not None and abs(inferred - sample_rate_hz) / sample_rate_hz > 0.01:
            raise ValueError(
                f"{path}: time column implies {inferred:.6g} Hz, "
                f"but --fs is {sample_rate_hz:.6g} Hz"
            )

    if not channel_names:
        raise ValueError(f"{path} has no channel columns")

    channels = {name: columns[name] for name in channel_names}
    lengths = {name: values.size for name, values in channels.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{path} channel lengths differ: {lengths}")
    if time_s is not None and time_s.size != next(iter(lengths.values())):
        raise ValueError(f"{path} time column length does not match the channels")

    return TimeHistory(
        path=path,
        time_s=time_s,
        channels=channels,
        sample_rate_hz=sample_rate_hz,
    )


def load_spec(path: str | Path, unit: str = "unit^2/Hz") -> BreakpointSpec:
    path = Path(path)
    header, rows = _read_csv(path)
    if len(header) < 2:
        raise ValueError(f"{path} needs frequency and ASD columns")

    freq_name = _find_column(header, {"frequency_hz", "freq_hz", "frequency", "freq", "hz", "f"})
    asd_name = _find_column(
        header,
        {"asd", "psd", "asd_unit2_hz", "g2_hz", "g^2/hz", "value"},
    )
    if freq_name is None or asd_name is None:
        freq_name, asd_name = header[0], header[1]

    columns = _columns_from_rows(header, rows)
    frequency_hz = columns[freq_name]
    asd = columns[asd_name]
    if frequency_hz.size < 2:
        raise ValueError(f"{path} needs at least two breakpoints")
    if np.any(np.diff(frequency_hz) <= 0):
        raise ValueError(f"{path} frequencies must increase")
    if np.any(asd <= 0):
        raise ValueError(f"{path} ASD values must be positive")

    return BreakpointSpec(path=path, frequency_hz=frequency_hz, asd=asd, unit=unit)


def write_csv(path: str | Path, header: list[str], rows: list[list[object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        try:
            raw_header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path} is empty") from exc
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    header = [cell.strip() or f"column_{index + 1}" for index, cell in enumerate(raw_header)]
    if _looks_numeric_row(header):
        width = len(header)
        names = [f"column_{index + 1}" for index in range(width)]
        data = [header] + rows
        return names, data
    return header, rows


def _columns_from_rows(header: list[str], rows: list[list[str]]) -> dict[str, np.ndarray]:
    width = len(header)
    values: dict[str, list[float]] = {name: [] for name in header}
    for row_index, row in enumerate(rows, start=2):
        if len(row) < width:
            raise ValueError(f"row {row_index} has {len(row)} columns, expected {width}")
        for name, cell in zip(header, row, strict=False):
            text = cell.strip()
            if text == "":
                values[name].append(np.nan)
                continue
            try:
                values[name].append(float(text))
            except ValueError as exc:
                raise ValueError(f"row {row_index} column {name!r} is not numeric: {cell!r}") from exc
    return {name: np.asarray(column, dtype=float) for name, column in values.items()}


def _resolve_time_column(header: list[str], time_column: str | None) -> str | None:
    if time_column is not None:
        if time_column not in header:
            raise ValueError(f"time column {time_column!r} not in {header}")
        return time_column
    for name in header:
        if name.strip().lower() in TIME_NAMES:
            return name
    return None


def _find_column(header: list[str], names: set[str]) -> str | None:
    for name in header:
        if name.strip().lower() in names:
            return name
    return None


def _sample_rate_from_time(time_s: np.ndarray) -> float | None:
    if time_s.size < 2 or np.any(~np.isfinite(time_s)):
        return None
    dt = np.diff(time_s)
    if np.any(dt <= 0):
        return None
    median_dt = float(np.median(dt))
    if median_dt <= 0:
        return None
    return 1.0 / median_dt


def _looks_numeric_row(cells: list[str]) -> bool:
    try:
        for cell in cells:
            float(cell)
    except ValueError:
        return False
    return True
