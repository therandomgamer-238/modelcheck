"""Solve, expand, and recover a reduced or coupled Craig-Bampton model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4

from modeset.couple import (
    CoupledReducedModel,
    assemble_craig_bampton,
    couple_deliveries,
    expand_coupled_sides,
    project_coupled_load,
)
from modeset.delivery import Delivery, LoadPoint, read_delivery
from modeset.recover import (
    expand_bset,
    project_load_point,
    recover_bset_displacement,
    recover_displacement,
    recover_force,
)
from modeset.reduce import ReducedModel, reduce_bset


def _matrix(store: dict, name: str) -> np.ndarray | None:
    if name not in store:
        return None
    value = store[name]
    matrix = value[0] if isinstance(value, tuple) else value
    array = np.asarray(matrix)
    if array.ndim != 2 or min(array.shape) < 1:
        return None
    return array


def _load_identity(directory: Path) -> dict:
    identity_path = directory / "identity.json"
    if not identity_path.exists():
        raise FileNotFoundError(f"no identity.json in {directory}")
    return json.loads(identity_path.read_text())


def _resolve_path(raw: str, directory: Path) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    candidate = directory / path
    if candidate.exists():
        return candidate
    return path


def model_kind(directory: str | Path) -> str:
    """Return 'reduced', 'coupled', 'solve', or 'expand' for a written directory."""
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"model directory not found: {path}")
    identity = _load_identity(path)
    if (path / "solution.npz").exists():
        return "solve"
    if (path / "expanded.npz").exists():
        return "expand"
    if (path / "recovered.npz").exists():
        return "recover"
    kind = identity.get("kind")
    if kind in {"reduced", "coupled", "solve", "expand", "recover"}:
        return str(kind)
    if (path / "coupled.op4").exists() or ("left" in identity and "right" in identity and "coupling" in identity):
        return "coupled"
    if (path / "reduced.op4").exists() or "reduced_dof" in identity:
        return "reduced"
    raise ValueError(f"{path} is not a reduced, coupled, solve, or expand directory")


def _kept_indices(delivery: Delivery, identity: dict) -> np.ndarray:
    kept = identity.get("kept_physical_bset") or []
    if not kept:
        return np.zeros(0, dtype=int)
    lookup = delivery.bset_lookup()
    indices = []
    for item in kept:
        key = (int(item["grid"]), int(item["component"]))
        if key not in lookup:
            raise KeyError(f"kept physical grid {key[0]} component {key[1]} is not on the B-set")
        indices.append(lookup[key])
    return np.asarray(indices, dtype=int)


def read_reduced_model(directory: str | Path, delivery_path: str | Path | None = None) -> tuple[Delivery, ReducedModel]:
    """Read a reduced delivery written by `modeset reduce`."""
    path = Path(directory)
    identity = _load_identity(path)
    source = delivery_path or identity.get("delivery")
    if source is None:
        raise ValueError(f"{path} does not name the original delivery; pass the delivery directory")
    delivery = read_delivery(_resolve_path(str(source), path))
    op4_path = path / "reduced.op4"
    if not op4_path.exists():
        raise FileNotFoundError(f"no reduced.op4 in {path}")
    store = op4.load(op4_path)
    mass = _matrix(store, "mxx")
    stiffness = _matrix(store, "kxx")
    transform = _matrix(store, "tb")
    basis = _matrix(store, "phib")
    if mass is None or stiffness is None or transform is None or basis is None:
        raise ValueError(f"{op4_path} is missing mxx, kxx, tb, or phib")
    reduced = ReducedModel(
        mass=np.asarray(mass, dtype=float),
        stiffness=np.asarray(stiffness, dtype=float),
        transform=np.asarray(transform, dtype=float),
        interface_basis=np.asarray(basis, dtype=float),
        n_interface_kept=int(identity.get("interface_modes", basis.shape[1])),
        kept_physical_indices=_kept_indices(delivery, identity),
        reduced_qset=list(identity.get("reduced_coordinates") or []),
        displacement_otm=_matrix(store, "mug1"),
        force_ltm=_matrix(store, "mef1"),
        force_ltm_a=_matrix(store, "ltm_a"),
        force_ltm_d=_matrix(store, "ltm_d"),
    )
    if reduced.transform.shape != (delivery.ndof, reduced.ndof):
        rebuilt = reduce_bset(
            delivery,
            reduced.n_interface_kept,
            keep_physical=[
                (int(item["grid"]), int(item["component"])) for item in (identity.get("kept_physical_bset") or [])
            ]
            or None,
            basis=reduced.interface_basis,
        )
        reduced = rebuilt
    return delivery, reduced


def read_coupled_model(
    directory: str | Path,
    left_path: str | Path | None = None,
    right_path: str | Path | None = None,
) -> CoupledReducedModel:
    """Read a coupled reduced model written by `modeset couple`."""
    path = Path(directory)
    identity = _load_identity(path)
    left_source = left_path or identity.get("left")
    right_source = right_path or identity.get("right")
    if left_source is None or right_source is None:
        raise ValueError(f"{path} does not name both deliveries; pass the left and right directories")
    left = read_delivery(_resolve_path(str(left_source), path))
    right = read_delivery(_resolve_path(str(right_source), path))
    op4_path = path / "coupled.op4"
    if not op4_path.exists():
        raise FileNotFoundError(f"no coupled.op4 in {path}")
    store = op4.load(op4_path)
    mass = _matrix(store, "mxx")
    stiffness = _matrix(store, "kxx")
    basis = _matrix(store, "phib")
    if mass is None or stiffness is None or basis is None:
        raise ValueError(f"{op4_path} is missing mxx, kxx, or phib")
    n_keep = int(identity.get("interface_modes", basis.shape[1]))
    bset_map = identity.get("bset_pairs")
    physical = assemble_craig_bampton(left, right, bset_map)
    rebuilt = couple_deliveries(left, right, n_keep, bset_map)
    if rebuilt.ndof != mass.shape[0]:
        raise ValueError("coupled matrices do not match the named deliveries and interface-mode count")
    return CoupledReducedModel(
        mass=np.asarray(mass, dtype=float),
        stiffness=np.asarray(stiffness, dtype=float),
        physical=physical,
        left_reduced=rebuilt.left_reduced,
        right_reduced=rebuilt.right_reduced,
        interface_basis=np.asarray(basis, dtype=float),
        n_interface_kept=int(basis.shape[1]),
    )


def find_load_point(delivery: Delivery, name: str | None, grid: int | None, component: int | None) -> LoadPoint:
    """Find a named load point, or a grid and component, on one delivery."""
    if name:
        matches = [point for point in delivery.load_points if point.name == name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"load point {name!r} is not unique")
        raise ValueError(f"delivery has no load point named {name!r}")
    if grid is None or component is None:
        raise ValueError("a load needs --load-point or both --grid and --component")
    for point in delivery.load_points:
        if point.grid == int(grid) and point.component == int(component):
            return point
    recovery_row = delivery.recovery_lookup().get((int(grid), int(component)))
    where = (
        "B-set degree of freedom"
        if (int(grid), int(component)) in delivery.bset_lookup()
        else "omitted interior degree of freedom"
    )
    return LoadPoint(
        name=f"grid {grid} component {component}",
        grid=int(grid),
        component=int(component),
        where=where,
        recovery_row=recovery_row,
    )


def resolve_coupled_load(
    coupled: CoupledReducedModel,
    *,
    name: str | None = None,
    grid: int | None = None,
    component: int | None = None,
    side: str | None = None,
) -> tuple[str, LoadPoint]:
    """Choose the side and load point for a coupled solve."""
    if side is not None and side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    sides = [side] if side else ["left", "right"]
    found: list[tuple[str, LoadPoint]] = []
    errors: list[str] = []
    for candidate in sides:
        delivery = coupled.physical.left if candidate == "left" else coupled.physical.right
        try:
            found.append((candidate, find_load_point(delivery, name, grid, component)))
        except ValueError as exc:
            errors.append(f"{candidate}: {exc}")
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError("load point exists on both sides; pass --side left or --side right")
    raise ValueError("; ".join(errors) if errors else "could not find the load point")


def harmonic_response(
    mass: np.ndarray,
    stiffness: np.ndarray,
    force: np.ndarray,
    freq_hz: float,
    loss: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic displacement and acceleration at one frequency."""
    omega = 2.0 * np.pi * float(freq_hz)
    dynamic = (1.0 + 1j * float(loss)) * stiffness - (omega**2) * mass
    displacement = np.linalg.solve(dynamic, force)
    acceleration = -(omega**2) * displacement
    return displacement, acceleration


def static_response(stiffness: np.ndarray, force: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Static displacement with zero acceleration."""
    displacement = np.linalg.solve(stiffness, force)
    return displacement, np.zeros_like(displacement)


@dataclass
class SolveResult:
    """Reduced-coordinate solution of one load case."""

    kind: str
    model: str
    q_red: np.ndarray
    q_red_ddot: np.ndarray
    force_red: np.ndarray
    freq_hz: float | None
    loss: float
    static: bool
    load_point: dict
    side: str | None
    amplitude: float

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "model": self.model,
            "reduced_dof": int(self.q_red.size),
            "freq_hz": self.freq_hz,
            "loss": self.loss,
            "static": self.static,
            "load_point": self.load_point,
            "side": self.side,
            "amplitude": self.amplitude,
            "response_norm": float(np.linalg.norm(self.q_red)),
        }


def solve_reduced_model(
    delivery: Delivery,
    reduced: ReducedModel,
    point: LoadPoint,
    *,
    freq_hz: float | None = None,
    loss: float = 0.02,
    static: bool = False,
    amplitude: float = 1.0,
    model: str = "",
) -> SolveResult:
    """Project a load onto the reduced model and solve."""
    force_red = project_load_point(delivery, point, reduced, amplitude=amplitude)
    if static:
        q_red, q_red_ddot = static_response(reduced.stiffness, force_red)
        used_freq = None
    else:
        if freq_hz is None:
            raise ValueError("a harmonic solve needs a frequency")
        q_red, q_red_ddot = harmonic_response(reduced.mass, reduced.stiffness, force_red, freq_hz, loss)
        used_freq = float(freq_hz)
    return SolveResult(
        kind="reduced",
        model=model,
        q_red=q_red,
        q_red_ddot=q_red_ddot,
        force_red=np.asarray(force_red),
        freq_hz=used_freq,
        loss=float(loss),
        static=bool(static),
        load_point={"name": point.name, "grid": point.grid, "component": point.component, "where": point.where},
        side=None,
        amplitude=float(amplitude),
    )


def solve_coupled_model(
    coupled: CoupledReducedModel,
    point: LoadPoint,
    *,
    side: str,
    freq_hz: float | None = None,
    loss: float = 0.02,
    static: bool = False,
    amplitude: float = 1.0,
    model: str = "",
) -> SolveResult:
    """Project a load onto the coupled reduced model and solve."""
    force_red = project_coupled_load(coupled, point, side=side, amplitude=amplitude)
    if static:
        q_red, q_red_ddot = static_response(coupled.stiffness, force_red)
        used_freq = None
    else:
        if freq_hz is None:
            raise ValueError("a harmonic solve needs a frequency")
        q_red, q_red_ddot = harmonic_response(coupled.mass, coupled.stiffness, force_red, freq_hz, loss)
        used_freq = float(freq_hz)
    return SolveResult(
        kind="coupled",
        model=model,
        q_red=q_red,
        q_red_ddot=q_red_ddot,
        force_red=np.asarray(force_red),
        freq_hz=used_freq,
        loss=float(loss),
        static=bool(static),
        load_point={"name": point.name, "grid": point.grid, "component": point.component, "where": point.where},
        side=side,
        amplitude=float(amplitude),
    )


def write_solve_result(result: SolveResult, out_dir: str | Path, model_dir: str | Path) -> Path:
    """Write the reduced solution and the identities needed to expand it."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        **result.summary(),
        "kind": "solve",
        "model": str(Path(model_dir).resolve()),
        "model_kind": result.kind,
    }
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    np.savez(
        directory / "solution.npz",
        q_red=result.q_red,
        q_red_ddot=result.q_red_ddot,
        force_red=result.force_red,
    )
    return directory


def read_solve_result(directory: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    path = Path(directory)
    identity = _load_identity(path)
    solution_path = path / "solution.npz"
    if not solution_path.exists():
        raise FileNotFoundError(f"no solution.npz in {path}")
    stored = np.load(solution_path)
    arrays = {name: stored[name] for name in stored.files}
    return identity, arrays


def expand_solution(
    solve_dir: str | Path,
    *,
    delivery_path: str | Path | None = None,
    left_path: str | Path | None = None,
    right_path: str | Path | None = None,
) -> dict:
    """Expand a reduced solve back to Craig-Bampton coordinates and physical B-set motion."""
    identity, arrays = read_solve_result(solve_dir)
    model_dir = Path(identity["model"])
    q_red = arrays["q_red"]
    q_red_ddot = arrays["q_red_ddot"]
    model_kind_name = identity.get("model_kind") or model_kind(model_dir)
    if model_kind_name == "coupled":
        coupled = read_coupled_model(model_dir, left_path=left_path, right_path=right_path)
        expanded = expand_coupled_sides(coupled, q_red)
        expanded_ddot = expand_coupled_sides(coupled, q_red_ddot)
        return {
            "kind": "coupled",
            "model": str(model_dir),
            "solve": str(Path(solve_dir).resolve()),
            "bset": expanded["bset"],
            "bset_ddot": expanded_ddot["bset"],
            "left_cb": expanded["left_cb"],
            "right_cb": expanded["right_cb"],
            "left_cb_ddot": expanded_ddot["left_cb"],
            "right_cb_ddot": expanded_ddot["right_cb"],
            "physical_bset": int(expanded["bset"].size),
            "bset_norm": float(np.linalg.norm(expanded["bset"])),
        }
    delivery, reduced = read_reduced_model(model_dir, delivery_path=delivery_path)
    q_cb = expand_bset(reduced, q_red)
    q_cb_ddot = expand_bset(reduced, q_red_ddot)
    bset = recover_bset_displacement(delivery, q_cb)
    return {
        "kind": "reduced",
        "model": str(model_dir),
        "solve": str(Path(solve_dir).resolve()),
        "delivery": str(delivery.path),
        "q_cb": q_cb,
        "q_cb_ddot": q_cb_ddot,
        "bset": bset,
        "bset_ddot": recover_bset_displacement(delivery, q_cb_ddot),
        "physical_bset": int(bset.size),
        "bset_norm": float(np.linalg.norm(bset)),
    }


def write_expanded(expanded: dict, out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in expanded.items() if isinstance(value, np.ndarray)}
    identity = {
        "kind": "expand",
        "model": expanded["model"],
        "solve": expanded["solve"],
        "model_kind": expanded["kind"],
        "physical_bset": expanded["physical_bset"],
        "bset_norm": float(np.linalg.norm(expanded["bset"])),
    }
    if "delivery" in expanded:
        identity["delivery"] = expanded["delivery"]
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    np.savez(directory / "expanded.npz", **arrays)
    return directory


def read_expanded(directory: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    path = Path(directory)
    identity = _load_identity(path)
    expanded_path = path / "expanded.npz"
    if not expanded_path.exists():
        raise FileNotFoundError(f"no expanded.npz in {path}")
    stored = np.load(expanded_path)
    arrays = {name: stored[name] for name in stored.files}
    return identity, arrays


def recover_expanded(
    directory: str | Path,
    *,
    delivery_path: str | Path | None = None,
    left_path: str | Path | None = None,
    right_path: str | Path | None = None,
) -> dict:
    """Recover physical B-set displacement and interface force from an expand or solve directory."""
    path = Path(directory)
    kind = model_kind(path)
    if kind == "solve":
        expanded = expand_solution(
            path,
            delivery_path=delivery_path,
            left_path=left_path,
            right_path=right_path,
        )
        model_dir = Path(expanded["model"])
        arrays = expanded
        model_kind_name = expanded["kind"]
    elif kind == "expand":
        identity, arrays = read_expanded(path)
        model_dir = Path(identity["model"])
        model_kind_name = identity.get("model_kind") or model_kind(model_dir)
        expanded = {"kind": model_kind_name, "model": str(model_dir), **arrays}
    else:
        raise ValueError("recover needs a solve or expand directory")

    if model_kind_name == "coupled":
        coupled = read_coupled_model(model_dir, left_path=left_path, right_path=right_path)
        left = coupled.physical.left
        right = coupled.physical.right
        left_cb = arrays["left_cb"]
        right_cb = arrays["right_cb"]
        left_ddot = arrays.get("left_cb_ddot")
        right_ddot = arrays.get("right_cb_ddot")
        recovered = {
            "kind": "coupled",
            "model": str(model_dir),
            "bset": arrays["bset"],
            "left_displacement": recover_displacement(left, left_cb),
            "right_displacement": recover_displacement(right, right_cb),
            "left_force": recover_force(left, left_cb, left_ddot),
            "right_force": recover_force(right, right_cb, right_ddot),
        }
        recovered["physical_bset"] = int(recovered["bset"].size)
        recovered["left_force_norm"] = float(np.linalg.norm(recovered["left_force"]))
        recovered["right_force_norm"] = float(np.linalg.norm(recovered["right_force"]))
        return recovered

    delivery, _reduced = read_reduced_model(model_dir, delivery_path=delivery_path)
    q_cb = arrays["q_cb"]
    q_cb_ddot = arrays.get("q_cb_ddot")
    recovered = {
        "kind": "reduced",
        "model": str(model_dir),
        "delivery": str(delivery.path),
        "bset": recover_bset_displacement(delivery, q_cb),
        "displacement": recover_displacement(delivery, q_cb),
        "physical_bset": int(delivery.n_bset),
    }
    try:
        recovered["force"] = recover_force(delivery, q_cb, q_cb_ddot)
        recovered["force_norm"] = float(np.linalg.norm(recovered["force"]))
    except ValueError as exc:
        recovered["force_error"] = str(exc)
    recovered["bset_norm"] = float(np.linalg.norm(recovered["bset"]))
    return recovered


def write_recovered(recovered: dict, out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in recovered.items() if isinstance(value, np.ndarray)}
    identity = {key: value for key, value in recovered.items() if not isinstance(value, np.ndarray)}
    identity["kind"] = "recover"
    identity["model_kind"] = recovered["kind"]
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    np.savez(directory / "recovered.npz", **arrays)
    return directory


def recover_summary(recovered: dict) -> dict:
    summary = {
        "kind": recovered["kind"],
        "model": recovered["model"],
        "physical_bset": recovered["physical_bset"],
        "bset_norm": float(np.linalg.norm(recovered["bset"])),
    }
    if recovered["kind"] == "coupled":
        summary["left_force_norm"] = recovered["left_force_norm"]
        summary["right_force_norm"] = recovered["right_force_norm"]
        summary["left_displacement_norm"] = float(np.linalg.norm(recovered["left_displacement"]))
        summary["right_displacement_norm"] = float(np.linalg.norm(recovered["right_displacement"]))
    else:
        summary["displacement_norm"] = float(np.linalg.norm(recovered["displacement"]))
        if "force_norm" in recovered:
            summary["force_norm"] = recovered["force_norm"]
        if "force_error" in recovered:
            summary["force_error"] = recovered["force_error"]
    return summary
