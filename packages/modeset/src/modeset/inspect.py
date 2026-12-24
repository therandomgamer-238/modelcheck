"""Modal properties and modal contributions of a reduced Craig-Bampton model or a coupled pair."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from modeset.couple import (
    CoupledReducedModel,
    couple_deliveries,
    expand_coupled_sides,
    recover_coupled_sides,
)
from modeset.delivery import Delivery, read_delivery
from modeset.recover import (
    expand_bset,
    recover_bset_displacement,
    recover_displacement,
    recover_force,
    recover_load_point_displacement,
)
from modeset.reduce import ReducedModel, load_residual_interface_basis, nearest_bset_patch, reduce_bset
from modeset.solve import (
    model_kind,
    read_coupled_model,
    read_reduced_model,
    solve_coupled_model,
    solve_reduced_model,
)

RIGID_NAMES = ("tx", "ty", "tz", "rx", "ry", "rz")
RIGID_HZ = 1.0e-3


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def modal_solution(mass: np.ndarray, stiffness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mass-normalized modes and frequencies of a reduced model."""
    values, modes = eigh(_symmetric(stiffness), _symmetric(mass))
    frequencies = np.sqrt(np.clip(values, 0.0, None)) / (2.0 * np.pi)
    for index in range(modes.shape[1]):
        pivot = int(np.argmax(np.abs(modes[:, index])))
        if modes[pivot, index] < 0.0:
            modes[:, index] *= -1.0
    return frequencies, modes


def rigid_bset_vectors(delivery: Delivery) -> dict[str, np.ndarray]:
    """Physical rigid-body motions of the delivered B-set."""
    coords = []
    for item in delivery.bset:
        xyz = delivery.grids.get(int(item["grid"])) or {"x": 0.0, "y": 0.0, "z": 0.0}
        coords.append((float(xyz["x"]), float(xyz["y"]), float(xyz["z"]), int(item["component"])))
    xyz = np.array([[c[0], c[1], c[2]] for c in coords], dtype=float)
    center = xyz.mean(axis=0) if xyz.size else np.zeros(3)
    vectors = {name: np.zeros(delivery.n_bset, dtype=float) for name in RIGID_NAMES}
    for i, (_x, _y, _z, component) in enumerate(coords):
        dx, dy, dz = xyz[i] - center
        if component == 1:
            vectors["tx"][i] = 1.0
            vectors["ry"][i] = dz
            vectors["rz"][i] = -dy
        elif component == 2:
            vectors["ty"][i] = 1.0
            vectors["rx"][i] = -dz
            vectors["rz"][i] = dx
        elif component == 3:
            vectors["tz"][i] = 1.0
            vectors["rx"][i] = dy
            vectors["ry"][i] = -dx
        elif component == 4:
            vectors["rx"][i] = 1.0
        elif component == 5:
            vectors["ry"][i] = 1.0
        elif component == 6:
            vectors["rz"][i] = 1.0
    if np.allclose(xyz, 0.0):
        for name in ("rx", "ry", "rz"):
            vectors[name][:] = 0.0
    return {name: vector for name, vector in vectors.items() if float(np.linalg.norm(vector)) > 0.0}


def _project_rigid(transform: np.ndarray, rigid_cb: np.ndarray) -> np.ndarray:
    reduced, *_ = np.linalg.lstsq(transform, rigid_cb, rcond=None)
    return np.asarray(reduced, dtype=float)


def _cb_rigid(delivery: Delivery, bset_rigid: np.ndarray) -> np.ndarray:
    rigid_cb = np.zeros(delivery.ndof, dtype=float)
    rigid_cb[delivery.bset_indices] = np.asarray(bset_rigid, dtype=float)
    return rigid_cb


def modal_mass_fractions(
    mass: np.ndarray,
    modes: np.ndarray,
    rigid_reduced: dict[str, np.ndarray],
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Effective modal mass fraction of each mode in each rigid direction."""
    mass = _symmetric(mass)
    fractions: dict[str, list[float]] = {}
    captured: dict[str, float] = {}
    for name, rigid in rigid_reduced.items():
        total = float(rigid @ mass @ rigid)
        values = []
        running = 0.0
        for index in range(modes.shape[1]):
            participation = float(modes[:, index] @ mass @ rigid)
            effective = participation * participation
            fraction = 0.0 if total <= 0.0 else effective / total
            values.append(fraction)
            running += fraction
        fractions[name] = values
        captured[name] = running
    return fractions, captured


def _reduced_rigid_vectors(delivery: Delivery, reduced: ReducedModel) -> dict[str, np.ndarray]:
    mapped = {}
    for name, bset_rigid in rigid_bset_vectors(delivery).items():
        mapped[name] = _project_rigid(reduced.transform, _cb_rigid(delivery, bset_rigid))
    return mapped


def _coupled_rigid_vectors(coupled: CoupledReducedModel) -> dict[str, np.ndarray]:
    left = coupled.physical.left
    n_left = coupled.physical.n_qset_left
    n_right = coupled.physical.n_qset_right
    mapped = {}
    for name, bset_rigid in rigid_bset_vectors(left).items():
        rigid = np.zeros(coupled.ndof, dtype=float)
        amplitudes, *_ = np.linalg.lstsq(coupled.interface_basis, bset_rigid, rcond=None)
        rigid[n_left + n_right :] = amplitudes
        mapped[name] = rigid
    return mapped


def _force_or_none(delivery: Delivery, q_cb: np.ndarray, q_cb_ddot: np.ndarray | None) -> np.ndarray | None:
    try:
        return recover_force(delivery, q_cb, q_cb_ddot)
    except ValueError:
        return None


def recover_reduced_shape(
    delivery: Delivery,
    reduced: ReducedModel,
    shape_red: np.ndarray,
    frequency_hz: float,
) -> dict:
    """Expand one reduced mode and recover physical B-set motion, displacement, and force."""
    q_cb = expand_bset(reduced, shape_red)
    omega = 2.0 * np.pi * float(frequency_hz)
    q_cb_ddot = -(omega**2) * q_cb
    recovered = {
        "q_cb": q_cb,
        "bset": recover_bset_displacement(delivery, q_cb),
        "displacement": recover_displacement(delivery, q_cb),
    }
    force = _force_or_none(delivery, q_cb, q_cb_ddot)
    if force is not None:
        recovered["force"] = force
    return recovered


def recover_coupled_shape(
    coupled: CoupledReducedModel,
    shape_red: np.ndarray,
    frequency_hz: float,
) -> dict:
    """Expand one coupled mode and recover physical interface quantities on each side."""
    omega = 2.0 * np.pi * float(frequency_hz)
    recovered = recover_coupled_sides(coupled, shape_red, -(omega**2) * np.asarray(shape_red))
    recovered["expanded"] = expand_coupled_sides(coupled, shape_red)
    return recovered


def _shape_summary(kind: str, recovered: dict) -> dict:
    summary = {
        "bset_norm": float(np.linalg.norm(recovered["bset"])),
        "physical_bset": int(np.asarray(recovered["bset"]).size),
    }
    if kind == "coupled":
        summary["left_displacement_norm"] = float(np.linalg.norm(recovered["left_displacement"]))
        summary["right_displacement_norm"] = float(np.linalg.norm(recovered["right_displacement"]))
        summary["left_force_norm"] = float(np.linalg.norm(recovered["left_force"]))
        summary["right_force_norm"] = float(np.linalg.norm(recovered["right_force"]))
    else:
        summary["displacement_norm"] = float(np.linalg.norm(recovered["displacement"]))
        if "force" in recovered:
            summary["force_norm"] = float(np.linalg.norm(recovered["force"]))
    peak = int(np.argmax(np.abs(recovered["bset"])))
    summary["peak_bset_index"] = peak
    summary["peak_bset_value"] = float(np.real(recovered["bset"][peak]))
    return summary


def inspect_reduced_model(
    delivery: Delivery,
    reduced: ReducedModel,
    *,
    loss: float = 0.02,
    mode: int | None = None,
    model: str = "",
) -> dict:
    """Frequencies, damping, modal mass fractions, and optional recovered mode shapes."""
    frequencies, modes = modal_solution(reduced.mass, reduced.stiffness)
    fractions, captured = modal_mass_fractions(reduced.mass, modes, _reduced_rigid_vectors(delivery, reduced))
    damping_ratio = 0.5 * float(loss)
    rows = []
    for index, frequency in enumerate(frequencies):
        row = {
            "mode": index + 1,
            "frequency_hz": float(frequency),
            "damping_ratio": damping_ratio,
            "loss": float(loss),
            "mass_fraction": {name: values[index] for name, values in fractions.items()},
        }
        rows.append(row)
    report = {
        "kind": "reduced",
        "model": model,
        "delivery": str(delivery.path),
        "craig_bampton_dof": delivery.ndof,
        "reduced_dof": reduced.ndof,
        "physical_bset": delivery.n_bset,
        "interface_modes": reduced.n_interface_kept,
        "loss": float(loss),
        "damping_ratio": damping_ratio,
        "mass_fraction_sum": captured,
        "modes": rows,
        "frequencies_hz": frequencies,
        "mode_shapes": modes,
    }
    if mode is not None:
        report["shape"] = _selected_reduced_shape(delivery, reduced, frequencies, modes, mode)
    return report


def _selected_reduced_shape(
    delivery: Delivery,
    reduced: ReducedModel,
    frequencies: np.ndarray,
    modes: np.ndarray,
    mode: int,
) -> dict:
    index = _mode_index(mode, modes.shape[1])
    recovered = recover_reduced_shape(delivery, reduced, modes[:, index], float(frequencies[index]))
    summary = _shape_summary("reduced", recovered)
    summary["mode"] = index + 1
    summary["frequency_hz"] = float(frequencies[index])
    summary["recovered"] = recovered
    return summary


def inspect_coupled_model(
    coupled: CoupledReducedModel,
    *,
    loss: float = 0.02,
    mode: int | None = None,
    model: str = "",
) -> dict:
    """Inspect a coupled reduced pair after the shared B-set has been reduced."""
    frequencies, modes = modal_solution(coupled.mass, coupled.stiffness)
    fractions, captured = modal_mass_fractions(coupled.mass, modes, _coupled_rigid_vectors(coupled))
    damping_ratio = 0.5 * float(loss)
    rows = []
    for index, frequency in enumerate(frequencies):
        rows.append(
            {
                "mode": index + 1,
                "frequency_hz": float(frequency),
                "damping_ratio": damping_ratio,
                "loss": float(loss),
                "mass_fraction": {name: values[index] for name, values in fractions.items()},
            }
        )
    report = {
        "kind": "coupled",
        "model": model,
        "left": str(coupled.physical.left.path),
        "right": str(coupled.physical.right.path),
        "craig_bampton_dof": coupled.physical.ndof,
        "reduced_dof": coupled.ndof,
        "physical_bset": coupled.physical.n_bset,
        "interface_modes": coupled.n_interface_kept,
        "loss": float(loss),
        "damping_ratio": damping_ratio,
        "mass_fraction_sum": captured,
        "modes": rows,
        "frequencies_hz": frequencies,
        "mode_shapes": modes,
    }
    if mode is not None:
        index = _mode_index(mode, modes.shape[1])
        recovered = recover_coupled_shape(coupled, modes[:, index], float(frequencies[index]))
        summary = _shape_summary("coupled", recovered)
        summary["mode"] = index + 1
        summary["frequency_hz"] = float(frequencies[index])
        summary["recovered"] = recovered
        report["shape"] = summary
    return report


def _mode_index(mode: int, count: int) -> int:
    if mode < 1 or mode > count:
        raise ValueError(f"mode must be between 1 and {count}")
    return int(mode) - 1


def _modal_amplitudes(
    modes: np.ndarray,
    frequencies: np.ndarray,
    mass: np.ndarray,
    force: np.ndarray,
    *,
    freq_hz: float | None,
    loss: float,
    static: bool,
) -> np.ndarray:
    participation = modes.T @ np.asarray(force)
    omega_n = 2.0 * np.pi * np.asarray(frequencies, dtype=float)
    amplitudes = np.zeros(modes.shape[1], dtype=complex)
    if static:
        elastic = omega_n > (2.0 * np.pi * RIGID_HZ)
        amplitudes[elastic] = participation[elastic] / (omega_n[elastic] ** 2)
        return amplitudes
    if freq_hz is None:
        raise ValueError("a harmonic contribution needs a frequency")
    omega = 2.0 * np.pi * float(freq_hz)
    denom = (omega_n**2) * (1.0 + 1j * float(loss)) - omega**2
    rigid = np.abs(denom) <= 1.0e-18
    amplitudes[~rigid] = participation[~rigid] / denom[~rigid]
    return amplitudes


def _contribution_fraction(total: np.ndarray, part: np.ndarray) -> float:
    total = np.asarray(total).reshape(-1)
    part = np.asarray(part).reshape(-1)
    denom = float(np.vdot(total, total).real)
    if denom <= 0.0:
        return 0.0
    return float(np.vdot(total, part).real / denom)


def probe_reduced_model(
    delivery: Delivery,
    reduced: ReducedModel,
    point,
    *,
    freq_hz: float | None = None,
    loss: float = 0.02,
    static: bool = False,
    amplitude: float = 1.0,
    model: str = "",
) -> dict:
    """Solve one load case and report each mode's contribution to the recovered response."""
    solved = solve_reduced_model(
        delivery,
        reduced,
        point,
        freq_hz=freq_hz,
        loss=loss,
        static=static,
        amplitude=amplitude,
        model=model,
    )
    frequencies, modes = modal_solution(reduced.mass, reduced.stiffness)
    amplitudes = _modal_amplitudes(
        modes,
        frequencies,
        reduced.mass,
        solved.force_red,
        freq_hz=freq_hz,
        loss=loss,
        static=static,
    )
    q_cb = expand_bset(reduced, solved.q_red)
    q_cb_ddot = expand_bset(reduced, solved.q_red_ddot)
    total_bset = recover_bset_displacement(delivery, q_cb)
    total_disp = recover_load_point_displacement(delivery, point, q_cb)
    total_force = _force_or_none(delivery, q_cb, q_cb_ddot)
    reconstructed = np.zeros_like(solved.q_red, dtype=complex)
    rows = []
    for index, frequency in enumerate(frequencies):
        q_mode = modes[:, index] * amplitudes[index]
        reconstructed = reconstructed + q_mode
        q_cb_mode = expand_bset(reduced, q_mode)
        q_cb_mode_ddot = solved.q_red_ddot * 0.0
        if not static and freq_hz is not None:
            q_cb_mode_ddot = -(2.0 * np.pi * float(freq_hz)) ** 2 * q_cb_mode
        bset = recover_bset_displacement(delivery, q_cb_mode)
        load_disp = recover_load_point_displacement(delivery, point, q_cb_mode)
        row = {
            "mode": index + 1,
            "frequency_hz": float(frequency),
            "damping_ratio": 0.5 * float(loss),
            "amplitude_real": float(np.real(amplitudes[index])),
            "amplitude_imag": float(np.imag(amplitudes[index])),
            "load_point_displacement": {
                "real": float(np.real(load_disp)),
                "imag": float(np.imag(load_disp)),
            },
            "load_point_fraction": _contribution_fraction(np.asarray([total_disp]), np.asarray([load_disp])),
            "bset_fraction": _contribution_fraction(total_bset, bset),
        }
        if total_force is not None:
            force = recover_force(delivery, q_cb_mode, q_cb_mode_ddot)
            row["force_fraction"] = _contribution_fraction(total_force, force)
        rows.append(row)
    report = {
        "kind": "reduced",
        "model": model,
        "delivery": str(delivery.path),
        "reduced_dof": reduced.ndof,
        "physical_bset": delivery.n_bset,
        "freq_hz": None if static else freq_hz,
        "static": bool(static),
        "loss": float(loss),
        "damping_ratio": 0.5 * float(loss),
        "load_point": {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where},
        "amplitude": float(amplitude),
        "load_point_displacement": {"real": float(np.real(total_disp)), "imag": float(np.imag(total_disp))},
        "bset_norm": float(np.linalg.norm(total_bset)),
        "reconstruction_error": float(
            np.linalg.norm(reconstructed - solved.q_red) / max(np.linalg.norm(solved.q_red), 1.0e-30)
        ),
        "modes": rows,
        "q_red": solved.q_red,
        "bset": total_bset,
        "displacement": recover_displacement(delivery, q_cb),
    }
    if total_force is not None:
        report["force_norm"] = float(np.linalg.norm(total_force))
        report["force"] = total_force
    return report


def probe_coupled_model(
    coupled: CoupledReducedModel,
    point,
    *,
    side: str,
    freq_hz: float | None = None,
    loss: float = 0.02,
    static: bool = False,
    amplitude: float = 1.0,
    model: str = "",
) -> dict:
    """Probe a coupled reduced pair and recover interface force on each side."""
    solved = solve_coupled_model(
        coupled,
        point,
        side=side,
        freq_hz=freq_hz,
        loss=loss,
        static=static,
        amplitude=amplitude,
        model=model,
    )
    frequencies, modes = modal_solution(coupled.mass, coupled.stiffness)
    amplitudes = _modal_amplitudes(
        modes,
        frequencies,
        coupled.mass,
        solved.force_red,
        freq_hz=freq_hz,
        loss=loss,
        static=static,
    )
    recovered = recover_coupled_sides(coupled, solved.q_red, solved.q_red_ddot)
    delivery = coupled.physical.left if side == "left" else coupled.physical.right
    q_cb = recovered["left_cb"] if side == "left" else recovered["right_cb"]
    total_disp = recover_load_point_displacement(delivery, point, q_cb)
    reconstructed = np.zeros_like(solved.q_red, dtype=complex)
    rows = []
    for index, frequency in enumerate(frequencies):
        q_mode = modes[:, index] * amplitudes[index]
        reconstructed = reconstructed + q_mode
        q_mode_ddot = np.zeros_like(q_mode)
        if not static and freq_hz is not None:
            q_mode_ddot = -(2.0 * np.pi * float(freq_hz)) ** 2 * q_mode
        mode_recovered = recover_coupled_sides(coupled, q_mode, q_mode_ddot)
        mode_cb = mode_recovered["left_cb"] if side == "left" else mode_recovered["right_cb"]
        load_disp = recover_load_point_displacement(delivery, point, mode_cb)
        rows.append(
            {
                "mode": index + 1,
                "frequency_hz": float(frequency),
                "damping_ratio": 0.5 * float(loss),
                "amplitude_real": float(np.real(amplitudes[index])),
                "amplitude_imag": float(np.imag(amplitudes[index])),
                "load_point_displacement": {
                    "real": float(np.real(load_disp)),
                    "imag": float(np.imag(load_disp)),
                },
                "load_point_fraction": _contribution_fraction(np.asarray([total_disp]), np.asarray([load_disp])),
                "bset_fraction": _contribution_fraction(recovered["bset"], mode_recovered["bset"]),
                "left_force_fraction": _contribution_fraction(recovered["left_force"], mode_recovered["left_force"]),
                "right_force_fraction": _contribution_fraction(recovered["right_force"], mode_recovered["right_force"]),
            }
        )
    report = {
        "kind": "coupled",
        "model": model,
        "left": str(coupled.physical.left.path),
        "right": str(coupled.physical.right.path),
        "reduced_dof": coupled.ndof,
        "physical_bset": coupled.physical.n_bset,
        "freq_hz": None if static else freq_hz,
        "static": bool(static),
        "loss": float(loss),
        "damping_ratio": 0.5 * float(loss),
        "side": side,
        "load_point": {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where},
        "amplitude": float(amplitude),
        "load_point_displacement": {"real": float(np.real(total_disp)), "imag": float(np.imag(total_disp))},
        "bset_norm": float(np.linalg.norm(recovered["bset"])),
        "left_force_norm": float(np.linalg.norm(recovered["left_force"])),
        "right_force_norm": float(np.linalg.norm(recovered["right_force"])),
        "reconstruction_error": float(
            np.linalg.norm(reconstructed - solved.q_red) / max(np.linalg.norm(solved.q_red), 1.0e-30)
        ),
        "modes": rows,
        "q_red": solved.q_red,
        "bset": recovered["bset"],
        "left_force": recovered["left_force"],
        "right_force": recovered["right_force"],
        "left_displacement": recovered["left_displacement"],
        "right_displacement": recovered["right_displacement"],
    }
    return report


def _reduce_delivery(delivery: Delivery, n_keep: int) -> ReducedModel:
    keep_physical = None
    if delivery.default_patch_grids:
        keep_physical = nearest_bset_patch(delivery, delivery.default_patch_grids)
    basis = None
    if delivery.default_load_residual:
        basis = load_residual_interface_basis(delivery, n_keep, load_residual=delivery.default_load_residual)
    return reduce_bset(delivery, n_keep, keep_physical=keep_physical, basis=basis)


def load_inspection_model(
    paths: list[Path],
    *,
    n_keep: int | None = None,
    bset_map=None,
    delivery_path: str | Path | None = None,
    left_path: str | Path | None = None,
    right_path: str | Path | None = None,
) -> tuple[str, dict]:
    """Load a reduced model, a coupled pair, or reduce/couple deliveries on the fly."""
    if len(paths) == 2:
        if n_keep is None:
            raise ValueError("coupling two deliveries needs --modes")
        left = read_delivery(paths[0])
        right = read_delivery(paths[1])
        coupled = couple_deliveries(left, right, n_keep, bset_map)
        return "coupled", {"coupled": coupled, "model": f"{paths[0]} + {paths[1]}"}
    if len(paths) != 1:
        raise ValueError("modal and contribution take one model, one delivery, or two deliveries")
    path = Path(paths[0])
    if path.is_dir():
        try:
            kind = model_kind(path)
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            kind = None
        if kind == "reduced":
            delivery, reduced = read_reduced_model(path, delivery_path=delivery_path)
            return "reduced", {"delivery": delivery, "reduced": reduced, "model": str(path)}
        if kind == "coupled":
            coupled = read_coupled_model(path, left_path=left_path, right_path=right_path)
            return "coupled", {"coupled": coupled, "model": str(path)}
        if kind in {"solve", "expand", "recover"}:
            raise ValueError("modal and contribution need a reduced model, a coupled model, or a delivery")
    if n_keep is None:
        raise ValueError("a delivery needs --modes, or pass a directory written by reduce or couple")
    delivery = read_delivery(path)
    reduced = _reduce_delivery(delivery, n_keep)
    return "reduced", {"delivery": delivery, "reduced": reduced, "model": str(path)}


def inspect_summary(report: dict) -> dict:
    summary = {
        "kind": report["kind"],
        "model": report["model"],
        "reduced_dof": report["reduced_dof"],
        "physical_bset": report["physical_bset"],
        "loss": report["loss"],
        "damping_ratio": report["damping_ratio"],
        "mass_fraction_sum": report["mass_fraction_sum"],
        "modes": [
            {
                "mode": row["mode"],
                "frequency_hz": row["frequency_hz"],
                "damping_ratio": row["damping_ratio"],
                "mass_fraction": row["mass_fraction"],
            }
            for row in report["modes"]
        ],
    }
    if "shape" in report:
        shape = {key: value for key, value in report["shape"].items() if key != "recovered"}
        summary["shape"] = shape
    return summary


def probe_summary(report: dict) -> dict:
    skip = {
        "q_red",
        "bset",
        "displacement",
        "force",
        "left_force",
        "right_force",
        "left_displacement",
        "right_displacement",
    }
    return {key: value for key, value in report.items() if key not in skip}


def write_inspection(report: dict, out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    if "frequencies_hz" in report:
        arrays["frequencies_hz"] = np.asarray(report["frequencies_hz"])
    if "mode_shapes" in report:
        arrays["mode_shapes"] = np.asarray(report["mode_shapes"])
    if "shape" in report and "recovered" in report["shape"]:
        recovered = report["shape"]["recovered"]
        for key, value in recovered.items():
            if isinstance(value, np.ndarray):
                arrays[f"shape_{key}"] = value
            elif isinstance(value, dict):
                for inner, item in value.items():
                    if isinstance(item, np.ndarray):
                        arrays[f"shape_{inner}"] = item
    payload = inspect_summary(report)
    (directory / "modal.json").write_text(json.dumps(payload, indent=2))
    if arrays:
        np.savez(directory / "modal.npz", **arrays)
    return directory


def write_probe(report: dict, out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in report.items() if isinstance(value, np.ndarray)}
    (directory / "contribution.json").write_text(json.dumps(probe_summary(report), indent=2))
    if arrays:
        np.savez(directory / "contribution.npz", **arrays)
    return directory


def format_inspect_table(report: dict) -> str:
    """Readable frequency, damping, and modal-mass table."""
    directions = list(report["mass_fraction_sum"])
    header = f"{'mode':>4}  {'frequency_hz':>12}  {'damping':>8}"
    for name in directions:
        header += f"  {name:>8}"
    lines = [
        f"{report['kind']}  reduced_dof={report['reduced_dof']}  physical_bset={report['physical_bset']}  "
        f"loss={report['loss']}  damping_ratio={report['damping_ratio']}",
        header,
    ]
    for row in report["modes"]:
        line = f"{row['mode']:4d}  {row['frequency_hz']:12.5f}  {row['damping_ratio']:8.4f}"
        for name in directions:
            line += f"  {row['mass_fraction'][name]:8.4f}"
        lines.append(line)
    sums = "  ".join(f"{name}={report['mass_fraction_sum'][name]:.4f}" for name in directions)
    lines.append(f"mass_fraction_sum  {sums}")
    if "shape" in report:
        shape = report["shape"]
        lines.append(
            f"mode {shape['mode']}  frequency_hz={shape['frequency_hz']:.5f}  "
            f"physical_bset={shape['physical_bset']}  bset_norm={shape['bset_norm']:.6g}"
        )
        if report["kind"] == "coupled":
            lines.append(
                f"left_force_norm={shape['left_force_norm']:.6g}  right_force_norm={shape['right_force_norm']:.6g}"
            )
        elif "force_norm" in shape:
            lines.append(f"displacement_norm={shape['displacement_norm']:.6g}  force_norm={shape['force_norm']:.6g}")
    return "\n".join(lines)


def format_probe_table(report: dict) -> str:
    """Readable modal-contribution table for one response solve."""
    freq = "static" if report["static"] else f"{report['freq_hz']} Hz"
    lines = [
        f"{report['kind']}  {freq}  loss={report['loss']}  damping_ratio={report['damping_ratio']}  "
        f"load={report['load_point']['name']}  reconstruction_error={report['reconstruction_error']:.3e}",
        f"{'mode':>4}  {'frequency_hz':>12}  {'load_frac':>9}  {'bset_frac':>9}  {'force_frac':>10}",
    ]
    for row in report["modes"]:
        force_frac = row.get("force_fraction", row.get("left_force_fraction", 0.0))
        lines.append(
            f"{row['mode']:4d}  {row['frequency_hz']:12.5f}  {row['load_point_fraction']:9.4f}  "
            f"{row['bset_fraction']:9.4f}  {force_frac:10.4f}"
        )
    if report["kind"] == "coupled":
        lines.append(
            f"physical_bset={report['physical_bset']}  left_force_norm={report['left_force_norm']:.6g}  "
            f"right_force_norm={report['right_force_norm']:.6g}"
        )
    else:
        force = report.get("force_norm")
        extra = "" if force is None else f"  force_norm={force:.6g}"
        lines.append(f"physical_bset={report['physical_bset']}  bset_norm={report['bset_norm']:.6g}{extra}")
    return "\n".join(lines)
