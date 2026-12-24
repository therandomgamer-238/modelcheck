"""Command-line interface for Craig-Bampton B-set reduction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modeset.check import check_delivery
from modeset.couple import (
    bset_pairs_from_index_map,
    check_coupled_deliveries,
    couple_deliveries,
    load_bset_map,
    write_coupled_delivery,
)
from modeset.delivery import read_delivery
from modeset.inspect import (
    format_inspect_table,
    format_probe_table,
    inspect_coupled_model,
    inspect_reduced_model,
    inspect_summary,
    load_inspection_model,
    probe_coupled_model,
    probe_reduced_model,
    probe_summary,
    write_inspection,
    write_probe,
)
from modeset.reduce import load_residual_interface_basis, nearest_bset_patch, reduce_bset, write_reduced_delivery
from modeset.solve import (
    expand_solution,
    find_load_point,
    model_kind,
    read_coupled_model,
    read_reduced_model,
    recover_expanded,
    recover_summary,
    resolve_coupled_load,
    solve_coupled_model,
    solve_reduced_model,
    write_expanded,
    write_recovered,
    write_solve_result,
)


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
        prog="modeset",
        description="Reduce a delivered Craig-Bampton B-set, couple two deliveries, and recover physical interface quantities.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    reduce_cmd = sub.add_parser("reduce", help="Reduce one delivery and write the reduced matrices.")
    reduce_cmd.add_argument("delivery", type=Path, help="Directory with the OP4 and identity files.")
    reduce_cmd.add_argument("--modes", type=int, required=True, help="Characteristic constraint modes to keep.")
    reduce_cmd.add_argument("--out", type=Path, required=True, help="Output directory.")
    reduce_cmd.add_argument(
        "--keep-grid",
        action="append",
        default=[],
        help="Keep a physical B-set grid as GRID or GRID.COMP. Repeat as needed.",
    )
    reduce_cmd.add_argument(
        "--patch-grids",
        type=int,
        default=None,
        help="Keep this many nearest B-set grids physical around the load. Uses the delivery default when omitted. Pass 0 to disable.",
    )
    reduce_cmd.add_argument(
        "--patch-origin",
        type=int,
        default=None,
        help="Grid used as the physical-patch origin. Defaults to the first B-set load point.",
    )
    reduce_cmd.add_argument(
        "--load-residual",
        default=None,
        help="Add B-set residual vectors for named load points: boundary, interior, or both. Uses the delivery default when omitted. Pass none to disable.",
    )
    reduce_cmd.add_argument(
        "--check",
        action="store_true",
        help="After writing, compare the reduced model with the unreduced Craig-Bampton delivery.",
    )
    reduce_cmd.add_argument("--cutoff", type=float, default=None, help="Frequency cutoff in Hz for --check.")
    reduce_cmd.add_argument("--loss", type=float, default=0.02, help="Structural damping loss factor for --check.")
    reduce_cmd.set_defaults(handler=_cmd_reduce)

    check_cmd = sub.add_parser("check", help="Run the validation suite on one delivery.")
    check_cmd.add_argument("delivery", type=Path, help="Directory with the OP4 and identity files.")
    check_cmd.add_argument("--modes", type=int, required=True, help="Characteristic constraint modes to keep.")
    check_cmd.add_argument("--cutoff", type=float, default=None, help="Frequency cutoff in Hz.")
    check_cmd.add_argument("--loss", type=float, default=0.02, help="Structural damping loss factor.")
    check_cmd.add_argument("--out", type=Path, default=None, help="Write the JSON report.")
    check_cmd.add_argument(
        "--keep-grid",
        action="append",
        default=[],
        help="Keep a physical B-set grid as GRID or GRID.COMP. Repeat as needed.",
    )
    check_cmd.add_argument(
        "--patch-grids",
        type=int,
        default=None,
        help="Keep this many nearest B-set grids physical around the load. Uses the delivery default when omitted. Pass 0 to disable.",
    )
    check_cmd.add_argument(
        "--patch-origin",
        type=int,
        default=None,
        help="Grid used as the physical-patch origin. Defaults to the first B-set load point.",
    )
    check_cmd.add_argument(
        "--load-residual",
        default=None,
        help="Add B-set residual vectors for named load points: boundary, interior, or both. Uses the delivery default when omitted. Pass none to disable.",
    )
    check_cmd.set_defaults(handler=_cmd_check)

    couple_cmd = sub.add_parser("couple", help="Couple two deliveries on a shared B-set and write the reduced model.")
    couple_cmd.add_argument("left", type=Path, help="First Craig-Bampton delivery directory.")
    couple_cmd.add_argument("right", type=Path, help="Second Craig-Bampton delivery directory.")
    couple_cmd.add_argument("--modes", type=int, required=True, help="Shared characteristic constraint modes to keep.")
    couple_cmd.add_argument("--out", type=Path, required=True, help="Output directory.")
    couple_cmd.add_argument(
        "--bset-map",
        type=Path,
        default=None,
        help="JSON or CSV map pairing left and right B-set grids when the deliveries do not share grid IDs.",
    )
    couple_cmd.add_argument(
        "--check",
        action="store_true",
        help="After writing, compare the reduced coupled model with the unreduced Craig-Bampton assembly.",
    )
    couple_cmd.set_defaults(handler=_cmd_couple)

    check_couple_cmd = sub.add_parser(
        "check-couple",
        help="Couple two deliveries and check frequencies, B-set displacement, and interface force.",
    )
    check_couple_cmd.add_argument("left", type=Path, help="First Craig-Bampton delivery directory.")
    check_couple_cmd.add_argument("right", type=Path, help="Second Craig-Bampton delivery directory.")
    check_couple_cmd.add_argument("--modes", type=int, required=True, help="Shared characteristic constraint modes to keep.")
    check_couple_cmd.add_argument(
        "--bset-map",
        type=Path,
        default=None,
        help="JSON or CSV map pairing left and right B-set grids when the deliveries do not share grid IDs.",
    )
    check_couple_cmd.add_argument("--out", type=Path, default=None, help="Write the JSON report.")
    check_couple_cmd.set_defaults(handler=_cmd_check_couple)

    solve_cmd = sub.add_parser("solve", help="Solve a reduced or coupled model for one load case.")
    solve_cmd.add_argument("model", type=Path, help="Directory written by reduce or couple.")
    solve_cmd.add_argument("--out", type=Path, required=True, help="Output directory.")
    solve_cmd.add_argument("--freq", type=float, default=None, help="Harmonic frequency in Hz.")
    solve_cmd.add_argument("--static", action="store_true", help="Solve the static response.")
    solve_cmd.add_argument("--loss", type=float, default=0.02, help="Structural damping loss factor.")
    solve_cmd.add_argument("--load-point", default=None, help="Named load point on the delivery.")
    solve_cmd.add_argument("--grid", type=int, default=None, help="Load-point grid.")
    solve_cmd.add_argument("--component", type=int, default=None, help="Load-point component.")
    solve_cmd.add_argument("--side", choices=("left", "right"), default=None, help="Coupled side that carries the load.")
    solve_cmd.add_argument("--amplitude", type=float, default=1.0, help="Load amplitude.")
    solve_cmd.add_argument("--delivery", type=Path, default=None, help="Original delivery for a reduced model.")
    solve_cmd.add_argument("--left", type=Path, default=None, help="Left delivery for a coupled model.")
    solve_cmd.add_argument("--right", type=Path, default=None, help="Right delivery for a coupled model.")
    solve_cmd.set_defaults(handler=_cmd_solve)

    expand_cmd = sub.add_parser("expand", help="Expand a reduced solve to physical B-set displacement.")
    expand_cmd.add_argument("solution", type=Path, help="Directory written by solve.")
    expand_cmd.add_argument("--out", type=Path, required=True, help="Output directory.")
    expand_cmd.add_argument("--delivery", type=Path, default=None, help="Original delivery for a reduced model.")
    expand_cmd.add_argument("--left", type=Path, default=None, help="Left delivery for a coupled model.")
    expand_cmd.add_argument("--right", type=Path, default=None, help="Right delivery for a coupled model.")
    expand_cmd.set_defaults(handler=_cmd_expand)

    recover_cmd = sub.add_parser(
        "recover",
        help="Recover physical B-set displacement and interface force from an expand or solve directory.",
    )
    recover_cmd.add_argument("result", type=Path, help="Directory written by expand or solve.")
    recover_cmd.add_argument("--out", type=Path, required=True, help="Output directory.")
    recover_cmd.add_argument("--delivery", type=Path, default=None, help="Original delivery for a reduced model.")
    recover_cmd.add_argument("--left", type=Path, default=None, help="Left delivery for a coupled model.")
    recover_cmd.add_argument("--right", type=Path, default=None, help="Right delivery for a coupled model.")
    recover_cmd.set_defaults(handler=_cmd_recover)

    modal_cmd = sub.add_parser(
        "modal",
        help="Print frequencies, damping, modal mass fractions, and optional mode shapes.",
    )
    _add_model_arguments(modal_cmd)
    modal_cmd.add_argument("--mode", type=int, default=None, help="Recover this mode shape on the physical B-set.")
    modal_cmd.add_argument("--loss", type=float, default=0.02, help="Structural damping loss factor.")
    modal_cmd.add_argument("--json", action="store_true", help="Print the JSON summary.")
    modal_cmd.add_argument("--out", type=Path, default=None, help="Write modal.json and mode arrays.")
    modal_cmd.add_argument("--check", action="store_true", help="Also run the optional Craig-Bampton checker.")
    modal_cmd.set_defaults(handler=_cmd_modal)

    contribution_cmd = sub.add_parser(
        "contribution",
        help="Solve one load case and print each mode's contribution to the recovered response.",
    )
    _add_model_arguments(contribution_cmd)
    contribution_cmd.add_argument("--freq", type=float, default=None, help="Harmonic frequency in Hz.")
    contribution_cmd.add_argument("--static", action="store_true", help="Use the static response.")
    contribution_cmd.add_argument("--loss", type=float, default=0.02, help="Structural damping loss factor.")
    contribution_cmd.add_argument("--load-point", default=None, help="Named load point on the delivery.")
    contribution_cmd.add_argument("--grid", type=int, default=None, help="Load-point grid.")
    contribution_cmd.add_argument("--component", type=int, default=None, help="Load-point component.")
    contribution_cmd.add_argument("--side", choices=("left", "right"), default=None, help="Coupled side that carries the load.")
    contribution_cmd.add_argument("--amplitude", type=float, default=1.0, help="Load amplitude.")
    contribution_cmd.add_argument("--json", action="store_true", help="Print the JSON summary.")
    contribution_cmd.add_argument("--out", type=Path, default=None, help="Write contribution.json and recovered arrays.")
    contribution_cmd.add_argument("--check", action="store_true", help="Also run the optional Craig-Bampton checker.")
    contribution_cmd.set_defaults(handler=_cmd_contribution)

    read_cmd = sub.add_parser("read", help="Print the delivery identities.")
    read_cmd.add_argument("delivery", type=Path)
    read_cmd.set_defaults(handler=_cmd_read)

    ui_cmd = sub.add_parser("ui", help="Open the interactive interface in a browser.")
    ui_cmd.add_argument("--host", default="127.0.0.1", help="Interface bind address.")
    ui_cmd.add_argument("--port", type=int, default=8765, help="Interface port.")
    ui_cmd.add_argument("--workdir", type=Path, default=None, help="Directory for written models and results.")
    ui_cmd.set_defaults(handler=_cmd_ui)
    return parser


def _add_model_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "models",
        nargs="+",
        type=Path,
        help="Reduced or coupled directory, one delivery, or two deliveries.",
    )
    command.add_argument("--modes", type=int, default=None, help="Interface modes when reducing or coupling a delivery.")
    command.add_argument("--delivery", type=Path, default=None, help="Original delivery for a reduced model.")
    command.add_argument("--left", type=Path, default=None, help="Left delivery for a coupled model.")
    command.add_argument("--right", type=Path, default=None, help="Right delivery for a coupled model.")
    command.add_argument(
        "--bset-map",
        type=Path,
        default=None,
        help="JSON or CSV map pairing left and right B-set grids when coupling two deliveries.",
    )


def _parse_keep_grid(values: list[str], delivery) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    components = sorted({int(item["component"]) for item in delivery.bset})
    for raw in values:
        if "." in raw:
            grid_text, component_text = raw.split(".", 1)
            kept.append((int(grid_text), int(component_text)))
            continue
        grid = int(raw)
        for component in components:
            kept.append((grid, component))
    return kept


def _keep_physical(args: argparse.Namespace, delivery) -> list[tuple[int, int]]:
    kept = _parse_keep_grid(args.keep_grid, delivery)
    patch_grids = args.patch_grids
    if patch_grids is None:
        patch_grids = delivery.default_patch_grids
    if patch_grids:
        kept.extend(nearest_bset_patch(delivery, patch_grids, origin_grid=args.patch_origin))
    return kept


def _load_residual(args: argparse.Namespace, delivery) -> str | None:
    if args.load_residual is None:
        return delivery.default_load_residual
    if str(args.load_residual).lower() in {"none", "off", "0"}:
        return None
    return str(args.load_residual)


def _print_check_summary(report: dict, out_dir: Path) -> int:
    (out_dir / "check.json").write_text(json.dumps(report, indent=2))
    if "cases" in report:
        summary = {
            "passed": report["passed"],
            "reduced_dof": report["reduced_dof"],
            "cases": [{"name": case["name"], "passed": case["passed"]} for case in report["cases"]],
        }
    else:
        summary = {
            "passed": report["passed"],
            "reduced_dof": report["reduced_dof"],
            "max_frequency_error": report["max_frequency_error"],
            "bset_displacement_relative_error": report["bset_displacement_relative_error"],
            "left_force_relative_error": report["left_force_relative_error"],
            "right_force_relative_error": report["right_force_relative_error"],
        }
    print(json.dumps(summary, indent=2))
    return 0 if report["passed"] else 1


def _cmd_reduce(args: argparse.Namespace) -> int:
    delivery = read_delivery(args.delivery)
    load_residual = _load_residual(args, delivery)
    basis = None if not load_residual else load_residual_interface_basis(delivery, args.modes, load_residual=load_residual)
    reduced = reduce_bset(
        delivery,
        args.modes,
        keep_physical=_keep_physical(args, delivery) or None,
        basis=basis,
    )
    write_reduced_delivery(delivery, reduced, args.out)
    print(
        json.dumps(
            {
                "delivery": str(args.delivery),
                "craig_bampton_dof": delivery.ndof,
                "bset": delivery.n_bset,
                "qset": delivery.n_qset,
                "interface_modes": reduced.n_interface_kept,
                "reduced_dof": reduced.ndof,
                "out": str(args.out),
            },
            indent=2,
        )
    )
    if not args.check:
        return 0
    report = check_delivery(
        delivery,
        args.modes,
        cutoff_hz=args.cutoff,
        loss=args.loss,
        keep_physical=_parse_keep_grid(args.keep_grid, delivery) or None,
        patch_grids=args.patch_grids,
        patch_origin=args.patch_origin,
        load_residual=load_residual,
    )
    return _print_check_summary(report.to_dict(), args.out)


def _cmd_check(args: argparse.Namespace) -> int:
    delivery = read_delivery(args.delivery)
    report = check_delivery(
        delivery,
        args.modes,
        cutoff_hz=args.cutoff,
        loss=args.loss,
        keep_physical=_parse_keep_grid(args.keep_grid, delivery) or None,
        patch_grids=args.patch_grids,
        patch_origin=args.patch_origin,
        load_residual=_load_residual(args, delivery),
    )
    payload = report.to_dict()
    text = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.write_text(text)
    summary = {
        "passed": report.passed,
        "reduced_dof": report.reduced_dof,
        "cases": [{"name": case.name, "passed": case.passed} for case in report.cases],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.passed else 1


def _cmd_couple(args: argparse.Namespace) -> int:
    left = read_delivery(args.left)
    right = read_delivery(args.right)
    bset_map = None if args.bset_map is None else load_bset_map(args.bset_map)
    coupled = couple_deliveries(left, right, args.modes, bset_map)
    write_coupled_delivery(coupled, args.out)
    print(
        json.dumps(
            {
                "left": str(args.left),
                "right": str(args.right),
                "physical_bset": coupled.physical.n_bset,
                "interface_modes": coupled.n_interface_kept,
                "craig_bampton_dof": coupled.physical.ndof,
                "reduced_dof": coupled.ndof,
                "reduced_below_full_bset": coupled.n_interface_kept < coupled.physical.n_bset,
                "out": str(args.out),
            },
            indent=2,
        )
    )
    if not args.check:
        return 0
    report = check_coupled_deliveries(left, right, args.modes, bset_map)
    return _print_check_summary(report, args.out)


def _cmd_check_couple(args: argparse.Namespace) -> int:
    left = read_delivery(args.left)
    right = read_delivery(args.right)
    bset_map = None if args.bset_map is None else load_bset_map(args.bset_map)
    report = check_coupled_deliveries(left, right, args.modes, bset_map)
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(text)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "reduced_dof": report["reduced_dof"],
                "max_frequency_error": report["max_frequency_error"],
                "bset_displacement_relative_error": report["bset_displacement_relative_error"],
                "left_force_relative_error": report["left_force_relative_error"],
                "right_force_relative_error": report["right_force_relative_error"],
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


def _cmd_solve(args: argparse.Namespace) -> int:
    if args.static and args.freq is not None:
        raise ValueError("pass either --static or --freq")
    if not args.static and args.freq is None:
        raise ValueError("solve needs --freq or --static")
    kind = model_kind(args.model)
    if kind == "coupled":
        coupled = read_coupled_model(args.model, left_path=args.left, right_path=args.right)
        side, point = resolve_coupled_load(
            coupled,
            name=args.load_point,
            grid=args.grid,
            component=args.component,
            side=args.side,
        )
        result = solve_coupled_model(
            coupled,
            point,
            side=side,
            freq_hz=args.freq,
            loss=args.loss,
            static=args.static,
            amplitude=args.amplitude,
            model=str(args.model),
        )
    elif kind == "reduced":
        delivery, reduced = read_reduced_model(args.model, delivery_path=args.delivery)
        point = find_load_point(delivery, args.load_point, args.grid, args.component)
        result = solve_reduced_model(
            delivery,
            reduced,
            point,
            freq_hz=args.freq,
            loss=args.loss,
            static=args.static,
            amplitude=args.amplitude,
            model=str(args.model),
        )
    else:
        raise ValueError("solve needs a directory written by reduce or couple")
    write_solve_result(result, args.out, args.model)
    print(json.dumps(result.summary() | {"out": str(args.out)}, indent=2))
    return 0


def _cmd_expand(args: argparse.Namespace) -> int:
    expanded = expand_solution(
        args.solution,
        delivery_path=args.delivery,
        left_path=args.left,
        right_path=args.right,
    )
    write_expanded(expanded, args.out)
    print(
        json.dumps(
            {
                "kind": expanded["kind"],
                "physical_bset": expanded["physical_bset"],
                "bset_norm": expanded["bset_norm"],
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


def _cmd_recover(args: argparse.Namespace) -> int:
    recovered = recover_expanded(
        args.result,
        delivery_path=args.delivery,
        left_path=args.left,
        right_path=args.right,
    )
    write_recovered(recovered, args.out)
    print(json.dumps(recover_summary(recovered) | {"out": str(args.out)}, indent=2))
    return 0


def _load_inspect_target(args: argparse.Namespace) -> tuple[str, dict]:
    bset_map = None if args.bset_map is None else load_bset_map(args.bset_map)
    return load_inspection_model(
        list(args.models),
        n_keep=args.modes,
        bset_map=bset_map,
        delivery_path=args.delivery,
        left_path=args.left,
        right_path=args.right,
    )


def _optional_check(args: argparse.Namespace, kind: str, loaded: dict) -> int:
    if not args.check:
        return 0
    if kind == "coupled":
        coupled = loaded["coupled"]
        pairs = [
            pair.as_dict()
            for pair in bset_pairs_from_index_map(
                coupled.physical.left,
                coupled.physical.right,
                coupled.physical.bset_map,
            )
        ]
        report = check_coupled_deliveries(
            coupled.physical.left,
            coupled.physical.right,
            coupled.n_interface_kept,
            pairs,
        )
        print(json.dumps({"passed": report["passed"], "reduced_dof": report["reduced_dof"]}, indent=2))
        return 0 if report["passed"] else 1
    delivery = loaded["delivery"]
    reduced = loaded["reduced"]
    keep_physical = [
        (int(delivery.bset[int(index)]["grid"]), int(delivery.bset[int(index)]["component"]))
        for index in reduced.kept_physical_indices
    ]
    report = check_delivery(
        delivery,
        reduced.n_interface_kept,
        loss=args.loss,
        keep_physical=keep_physical or None,
        patch_grids=0,
    )
    print(json.dumps({"passed": report.passed, "reduced_dof": report.reduced_dof}, indent=2))
    return 0 if report.passed else 1


def _cmd_modal(args: argparse.Namespace) -> int:
    kind, loaded = _load_inspect_target(args)
    if kind == "coupled":
        report = inspect_coupled_model(
            loaded["coupled"],
            loss=args.loss,
            mode=args.mode,
            model=loaded["model"],
        )
    else:
        report = inspect_reduced_model(
            loaded["delivery"],
            loaded["reduced"],
            loss=args.loss,
            mode=args.mode,
            model=loaded["model"],
        )
    if args.out is not None:
        write_inspection(report, args.out)
    if args.json:
        print(json.dumps(inspect_summary(report), indent=2))
    else:
        print(format_inspect_table(report))
    return _optional_check(args, kind, loaded)


def _cmd_contribution(args: argparse.Namespace) -> int:
    if args.static and args.freq is not None:
        raise ValueError("pass either --static or --freq")
    if not args.static and args.freq is None:
        raise ValueError("contribution needs --freq or --static")
    kind, loaded = _load_inspect_target(args)
    if kind == "coupled":
        coupled = loaded["coupled"]
        side, point = resolve_coupled_load(
            coupled,
            name=args.load_point,
            grid=args.grid,
            component=args.component,
            side=args.side,
        )
        report = probe_coupled_model(
            coupled,
            point,
            side=side,
            freq_hz=args.freq,
            loss=args.loss,
            static=args.static,
            amplitude=args.amplitude,
            model=loaded["model"],
        )
    else:
        delivery = loaded["delivery"]
        point = find_load_point(delivery, args.load_point, args.grid, args.component)
        report = probe_reduced_model(
            delivery,
            loaded["reduced"],
            point,
            freq_hz=args.freq,
            loss=args.loss,
            static=args.static,
            amplitude=args.amplitude,
            model=loaded["model"],
        )
    if args.out is not None:
        write_probe(report, args.out)
    if args.json:
        print(json.dumps(probe_summary(report), indent=2))
    else:
        print(format_probe_table(report))
    return _optional_check(args, kind, loaded)


def _cmd_ui(args: argparse.Namespace) -> int:
    from modeset.ui import run_ui

    return run_ui(host=args.host, port=args.port, workdir=args.workdir)


def _cmd_read(args: argparse.Namespace) -> int:
    delivery = read_delivery(args.delivery)
    print(
        json.dumps(
            {
                "source": delivery.source,
                "a_set_order": delivery.a_set_order,
                "craig_bampton_dof": delivery.ndof,
                "bset": delivery.n_bset,
                "qset": delivery.n_qset,
                "bset_first": delivery.bset[0],
                "qset_first": delivery.qset[0],
                "load_points": [
                    {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where}
                    for point in delivery.load_points
                ],
                "has_displacement_otm": delivery.displacement_otm is not None,
                "has_force_ltm": delivery.force_ltm is not None
                or (delivery.force_ltm_a is not None and delivery.force_ltm_d is not None),
            },
            indent=2,
        )
    )
    return 0
