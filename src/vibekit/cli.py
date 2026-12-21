"""Command-line interface for vibekit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vibekit.io import load_history, load_spec, write_csv
from vibekit.preflight import run_preflight
from vibekit.report import format_comparisons, format_preflight, format_spectra
from vibekit.spec import compare_to_spec
from vibekit.spectral import spectra_for_history


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vibekit",
        description="Preflight checks and batch reductions for vibration time histories.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Run preflight checks on a CSV time history.")
    _add_history_args(check)
    check.add_argument("--full-scale", type=float, default=None, help="DAQ full-scale amplitude.")
    check.add_argument("--json", action="store_true", help="Write a JSON report.")
    check.set_defaults(handler=_cmd_check)

    psd = sub.add_parser("psd", help="Compute Welch ASD and RMS for each channel.")
    _add_history_args(psd)
    psd.add_argument("--nperseg", type=int, default=None, help="Welch segment length.")
    psd.add_argument("--out", type=Path, default=None, help="Write ASD curves to CSV.")
    psd.set_defaults(handler=_cmd_psd)

    compare = sub.add_parser("compare", help="Compare channel ASDs to a breakpoint spec.")
    _add_history_args(compare)
    compare.add_argument("--spec", type=Path, required=True, help="Breakpoint spec CSV.")
    compare.add_argument("--nperseg", type=int, default=None)
    compare.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Allowed fractional exceedance above the spec ASD.",
    )
    compare.add_argument("--out", type=Path, default=None, help="Write comparison curves to CSV.")
    compare.set_defaults(handler=_cmd_compare)

    batch = sub.add_parser("batch", help="Reduce every CSV in a folder.")
    batch.add_argument("folder", type=Path)
    batch.add_argument("--pattern", default="*.csv")
    batch.add_argument("--fs", type=float, default=None)
    batch.add_argument("--unit", default="unit")
    batch.add_argument("--time-column", default=None)
    batch.add_argument("--spec", type=Path, default=None)
    batch.add_argument("--nperseg", type=int, default=None)
    batch.add_argument("--tolerance", type=float, default=0.0)
    batch.add_argument("--full-scale", type=float, default=None)
    batch.add_argument("--out", type=Path, default=Path("vibekit-batch.csv"))
    batch.set_defaults(handler=_cmd_batch)
    return parser


def _add_history_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("csv", type=Path)
    parser.add_argument("--fs", type=float, default=None, help="Sample rate in Hz.")
    parser.add_argument("--unit", default="unit", help="Amplitude unit, for example g.")
    parser.add_argument("--time-column", default=None)
    parser.add_argument("--channel", action="append", default=None, help="Limit to one channel.")


def _load(args: argparse.Namespace):
    return load_history(args.csv, sample_rate_hz=args.fs, time_column=args.time_column)


def _cmd_check(args: argparse.Namespace) -> int:
    history = _load(args)
    report = run_preflight(history, full_scale=args.full_scale)
    if args.json:
        payload = {
            "path": report.path,
            "ok": report.ok,
            "sample_rate_hz": report.sample_rate_hz,
            "findings": [finding.__dict__ for finding in report.findings],
            "channels": [
                {
                    "name": channel.name,
                    "ok": channel.ok,
                    "rms": channel.rms,
                    "peak": channel.peak,
                    "findings": [finding.__dict__ for finding in channel.findings],
                }
                for channel in report.channels
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight(report, args.unit), end="")
    return 0 if report.ok else 1


def _cmd_psd(args: argparse.Namespace) -> int:
    history = _load(args)
    report = run_preflight(history)
    if not report.ok:
        print(format_preflight(report, args.unit), end="", file=sys.stderr)
        return 1
    spectra = spectra_for_history(
        history,
        unit=args.unit,
        nperseg=args.nperseg,
        channels=args.channel,
    )
    print(format_spectra(spectra), end="")
    if args.out:
        _write_spectra(args.out, spectra)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    history = _load(args)
    report = run_preflight(history)
    if not report.ok:
        print(format_preflight(report, args.unit), end="", file=sys.stderr)
        return 1
    spec = load_spec(args.spec, unit=f"{args.unit}^2/Hz")
    spectra = spectra_for_history(
        history,
        unit=args.unit,
        nperseg=args.nperseg,
        channels=args.channel,
    )
    comparisons = [compare_to_spec(spectrum, spec, tolerance=args.tolerance) for spectrum in spectra]
    print(format_comparisons(comparisons, args.unit), end="")
    if args.out:
        _write_comparisons(args.out, comparisons)
    return 0 if all(item.passed for item in comparisons) else 1


def _cmd_batch(args: argparse.Namespace) -> int:
    files = sorted(path for path in args.folder.glob(args.pattern) if path.is_file())
    if not files:
        raise FileNotFoundError(f"no files matching {args.pattern} in {args.folder}")

    spec = load_spec(args.spec, unit=f"{args.unit}^2/Hz") if args.spec else None
    rows: list[list[object]] = []
    failed = False
    for path in files:
        history = load_history(path, sample_rate_hz=args.fs, time_column=args.time_column)
        report = run_preflight(history, full_scale=args.full_scale)
        warnings = _finding_codes(report, "warning")
        errors = _finding_codes(report, "error")
        if not report.ok:
            failed = True
            for channel in report.channels:
                rows.append(
                    [path.name, channel.name, "FAIL", "preflight", "", "", "", "", errors]
                )
            continue
        spectra = spectra_for_history(history, unit=args.unit, nperseg=args.nperseg)
        if spec is None:
            for spectrum in spectra:
                status = "WARN" if warnings else "PASS"
                rows.append(
                    [
                        path.name,
                        spectrum.channel,
                        status,
                        "psd",
                        f"{spectrum.rms:.6g}",
                        "",
                        "",
                        "",
                        warnings,
                    ]
                )
            continue
        for spectrum in spectra:
            comparison = compare_to_spec(spectrum, spec, tolerance=args.tolerance)
            if not comparison.passed:
                status = "FAIL"
                failed = True
            elif warnings:
                status = "WARN"
            else:
                status = "PASS"
            rows.append(
                [
                    path.name,
                    comparison.channel,
                    status,
                    "compare",
                    f"{comparison.measured_rms:.6g}",
                    f"{comparison.spec_rms:.6g}",
                    f"{comparison.max_ratio:.6g}",
                    f"{comparison.max_ratio_hz:.6g}",
                    warnings,
                ]
            )

    header = [
        "file",
        "channel",
        "status",
        "stage",
        f"measured_rms_{args.unit}",
        f"spec_rms_{args.unit}",
        "max_ratio",
        "max_ratio_hz",
        "preflight_notes",
    ]
    write_csv(args.out, header, rows)
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 1 if failed else 0


def _finding_codes(report, severity: str) -> str:
    codes = [finding.code for finding in report.findings if finding.severity == severity]
    for channel in report.channels:
        codes.extend(
            finding.code for finding in channel.findings if finding.severity == severity
        )
    return ";".join(dict.fromkeys(codes))


def _write_spectra(path: Path, spectra) -> None:
    frequency = spectra[0].frequency_hz
    header = ["frequency_hz"] + [f"{spectrum.channel}_asd" for spectrum in spectra]
    rows = []
    for index, freq in enumerate(frequency):
        rows.append([f"{freq:.8g}"] + [f"{spectrum.asd[index]:.8g}" for spectrum in spectra])
    write_csv(path, header, rows)


def _write_comparisons(path: Path, comparisons) -> None:
    header = ["frequency_hz"]
    for item in comparisons:
        header.extend([f"{item.channel}_asd", f"{item.channel}_spec"])
    rows = []
    for index, freq in enumerate(comparisons[0].frequency_hz):
        row: list[object] = [f"{freq:.8g}"]
        for item in comparisons:
            row.extend([f"{item.measured_asd[index]:.8g}", f"{item.spec_asd[index]:.8g}"])
        rows.append(row)
    write_csv(path, header, rows)
