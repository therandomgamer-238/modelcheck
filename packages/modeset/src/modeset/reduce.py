"""Characteristic constraint modes and the reduced Craig-Bampton matrices."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh, qr

from modeset.delivery import Delivery


@dataclass
class ReducedModel:
    """Craig-Bampton model after the physical B-set has been replaced."""

    mass: np.ndarray
    stiffness: np.ndarray
    transform: np.ndarray
    interface_basis: np.ndarray
    n_interface_kept: int
    kept_physical_indices: np.ndarray
    reduced_qset: list[dict]
    displacement_otm: np.ndarray | None
    force_ltm: np.ndarray | None
    force_ltm_a: np.ndarray | None
    force_ltm_d: np.ndarray | None

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])


def characteristic_constraint_basis(delivery: Delivery, n_keep: int) -> np.ndarray:
    """Lowest characteristic constraint modes of the delivered B-set."""
    if n_keep < 1:
        raise ValueError("keep at least one interface mode")
    b = delivery.bset_indices
    mass_bb = delivery.mass[np.ix_(b, b)]
    stiff_bb = delivery.stiffness[np.ix_(b, b)]
    _values, modes = eigh(stiff_bb, mass_bb)
    n_keep = min(int(n_keep), modes.shape[1])
    return modes[:, :n_keep]


def _load_point_force(delivery: Delivery, point) -> np.ndarray:
    force = np.zeros(delivery.ndof, dtype=float)
    row = point.recovery_row
    if row is None:
        row = delivery.recovery_lookup().get((point.grid, point.component))
    if delivery.displacement_otm is not None and row is not None:
        physical = np.zeros(delivery.displacement_otm.shape[0], dtype=float)
        physical[int(row)] = 1.0
        return delivery.displacement_otm.T @ physical
    bset_index = delivery.bset_lookup().get((point.grid, point.component))
    if bset_index is None:
        raise ValueError(
            f"load point grid {point.grid} component {point.component} "
            "is not on the B-set and has no output-transformation row"
        )
    force[delivery.bset_indices[bset_index]] = 1.0
    return force


def load_residual_interface_basis(
    delivery: Delivery,
    n_keep: int,
    *,
    load_residual: str = "boundary",
    residual_hz: float = 20.0,
) -> np.ndarray:
    """Characteristic constraint modes plus low-frequency load residuals on the B-set."""
    basis = characteristic_constraint_basis(delivery, n_keep)
    extras = []
    omega = 2.0 * np.pi * float(residual_hz)
    dynamic = delivery.stiffness - (omega**2) * delivery.mass
    for point in delivery.load_points:
        if load_residual != "both" and point.name != load_residual:
            continue
        force = _load_point_force(delivery, point)
        state = np.linalg.solve(dynamic, force)
        extras.append(np.real(state[delivery.bset_indices]))
    if not extras:
        raise ValueError(f"no load point matched load residual {load_residual!r}")
    extra = np.column_stack(extras)
    extra = extra - basis @ (basis.T @ extra)
    extra = _orthonormal(extra)
    if extra.size == 0:
        return basis
    return np.column_stack([basis, extra])


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    if columns.size == 0:
        return columns.reshape(columns.shape[0], 0)
    q, r, _ = qr(columns, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(r)) > 1.0e-8))
    return q[:, :rank]


def _keep_indices(delivery: Delivery, keep_physical: list[tuple[int, int]] | None) -> np.ndarray:
    if not keep_physical:
        return np.zeros(0, dtype=int)
    lookup = delivery.bset_lookup()
    indices = []
    for grid, component in keep_physical:
        key = (int(grid), int(component))
        if key not in lookup:
            raise KeyError(f"grid {grid} component {component} is not on the B-set")
        indices.append(lookup[key])
    return np.unique(np.asarray(indices, dtype=int))


def reduce_bset(
    delivery: Delivery,
    n_keep: int,
    *,
    keep_physical: list[tuple[int, int]] | None = None,
    basis: np.ndarray | None = None,
) -> ReducedModel:
    """Replace the physical B-set with interface-mode amplitudes.

    Fixed-interface modal coordinates stay in the solve set. Selected B-set
    degrees of freedom can stay physical. The remaining B-set motion is
    recovered later from the retained interface modes.
    """
    interface_basis = characteristic_constraint_basis(delivery, n_keep) if basis is None else np.asarray(basis, dtype=float)
    if interface_basis.shape[0] != delivery.n_bset:
        raise ValueError("interface basis row count must match the B-set")
    kept = _keep_indices(delivery, keep_physical)
    rest = np.setdiff1d(np.arange(delivery.n_bset), kept)
    if kept.size:
        reduced_basis = _orthonormal(interface_basis[rest, :])
    else:
        reduced_basis = interface_basis
    n_qset = delivery.n_qset
    n_red = n_qset + int(kept.size) + int(reduced_basis.shape[1])
    transform = np.zeros((delivery.ndof, n_red))
    transform[delivery.qset_indices, :n_qset] = np.eye(n_qset)
    if kept.size:
        transform[delivery.bset_indices[kept], n_qset : n_qset + kept.size] = np.eye(kept.size)
    if reduced_basis.size:
        transform[np.ix_(delivery.bset_indices[rest], np.arange(n_qset + kept.size, n_red))] = reduced_basis

    mass = transform.T @ delivery.mass @ transform
    stiffness = transform.T @ delivery.stiffness @ transform
    reduced_qset = list(delivery.qset)
    for local, bset_index in enumerate(kept):
        item = delivery.bset[int(bset_index)]
        reduced_qset.append(
            {
                "physical_bset": True,
                "grid": int(item["grid"]),
                "component": int(item["component"]),
                "index": n_qset + local,
            }
        )
    for mode in range(reduced_basis.shape[1]):
        reduced_qset.append({"interface_mode": mode + 1})

    def _project(matrix: np.ndarray | None) -> np.ndarray | None:
        if matrix is None:
            return None
        return matrix @ transform

    return ReducedModel(
        mass=0.5 * (mass + mass.T),
        stiffness=0.5 * (stiffness + stiffness.T),
        transform=transform,
        interface_basis=interface_basis,
        n_interface_kept=int(reduced_basis.shape[1]),
        kept_physical_indices=kept,
        reduced_qset=reduced_qset,
        displacement_otm=_project(delivery.displacement_otm),
        force_ltm=_project(delivery.force_ltm),
        force_ltm_a=_project(delivery.force_ltm_a),
        force_ltm_d=_project(delivery.force_ltm_d),
    )


def _bset_coordinates(delivery: Delivery) -> tuple[np.ndarray, list[int]]:
    coords = []
    components = []
    for item in delivery.bset:
        xyz = delivery.grids.get(int(item["grid"]))
        if xyz is None:
            raise ValueError("interface baseline needs B-set grid coordinates")
        coords.append((xyz["x"], xyz["y"], xyz["z"]))
        components.append(int(item["component"]))
    xyz = np.array(coords, dtype=float)
    if np.allclose(xyz, 0.0):
        raise ValueError("interface baseline needs B-set grid coordinates")
    return xyz, components


def rigid_interface_basis(delivery: Delivery) -> np.ndarray:
    """Rigid motions of the B-set from the delivered grid coordinates."""
    components = sorted({int(item["component"]) for item in delivery.bset})
    coords = []
    for item in delivery.bset:
        xyz = delivery.grids.get(int(item["grid"]))
        if xyz is None:
            raise ValueError("rigid interface baseline needs B-set grid coordinates")
        coords.append((xyz["x"], xyz["y"], xyz["z"], int(item["component"])))
    xyz = np.array([[c[0], c[1], c[2]] for c in coords], dtype=float)
    if np.allclose(xyz, 0.0):
        raise ValueError("rigid interface baseline needs B-set grid coordinates")
    center = xyz.mean(axis=0)
    basis = np.zeros((delivery.n_bset, 6))
    for i, (_x, _y, _z, component) in enumerate(coords):
        dx, dy, dz = xyz[i] - center
        if component == 1:
            basis[i, 0] = 1.0
            basis[i, 4] = dz
            basis[i, 5] = -dy
        elif component == 2:
            basis[i, 1] = 1.0
            basis[i, 3] = -dz
            basis[i, 5] = dx
        elif component == 3:
            basis[i, 2] = 1.0
            basis[i, 3] = dy
            basis[i, 4] = -dx
        elif component == 4:
            basis[i, 3] = 1.0
        elif component == 5:
            basis[i, 4] = 1.0
        elif component == 6:
            basis[i, 5] = 1.0
    keep = np.linalg.norm(basis, axis=0) > 0.0
    basis = basis[:, keep]
    q, r = np.linalg.qr(basis)
    rank = int(np.sum(np.abs(np.diag(r)) > 1.0e-10))
    return q[:, :rank]


def polynomial_interface_basis(delivery: Delivery) -> np.ndarray:
    """Rigid interface plus low-order stretch, shear, and bending fields."""
    rigid = rigid_interface_basis(delivery)
    xyz, components = _bset_coordinates(delivery)
    center = xyz.mean(axis=0)
    span = np.max(np.abs(xyz - center), axis=0)
    span[span == 0.0] = 1.0
    scaled = (xyz - center) / span
    extra = []
    for axis in range(3):
        if float(np.max(np.abs(scaled[:, axis]))) <= 1.0e-12:
            continue
        linear = scaled[:, axis]
        quadratic = linear * linear
        for field in (linear, quadratic):
            column_block = np.zeros((delivery.n_bset, 6))
            for i, component in enumerate(components):
                if 1 <= component <= 6:
                    column_block[i, component - 1] = field[i]
            extra.append(column_block)
    if not extra:
        return rigid
    extra_basis = np.hstack(extra)
    extra_basis = extra_basis - rigid @ (rigid.T @ extra_basis)
    q_extra, r = np.linalg.qr(extra_basis)
    keep = np.abs(np.diag(r)) > 1.0e-10
    if not np.any(keep):
        return rigid
    return np.column_stack([rigid, q_extra[:, keep]])


def nearest_bset_patch(
    delivery: Delivery,
    grid_count: int,
    origin_grid: int | None = None,
) -> list[tuple[int, int]]:
    """Keep the nearest B-set grids physical around a load grid."""
    if grid_count < 1:
        raise ValueError("keep at least one physical B-set grid in the patch")
    if origin_grid is None:
        lookup = delivery.bset_lookup()
        for point in delivery.load_points:
            if (point.grid, point.component) in lookup:
                origin_grid = point.grid
                break
        if origin_grid is None and delivery.load_points:
            origin_grid = delivery.load_points[0].grid
    if origin_grid is None:
        raise ValueError("a physical patch needs a load-point grid")
    origin = delivery.grids.get(int(origin_grid))
    if origin is None:
        raise ValueError(f"patch origin grid {origin_grid} has no coordinates")
    origin_xyz = np.array([origin["x"], origin["y"], origin["z"]], dtype=float)
    grids = sorted({int(item["grid"]) for item in delivery.bset})
    ranked = sorted(
        grids,
        key=lambda grid: float(
            np.linalg.norm(
                np.array(
                    [
                        delivery.grids[grid]["x"],
                        delivery.grids[grid]["y"],
                        delivery.grids[grid]["z"],
                    ],
                    dtype=float,
                )
                - origin_xyz
            )
        ),
    )
    wanted = set(ranked[: min(int(grid_count), len(ranked))])
    return [(int(item["grid"]), int(item["component"])) for item in delivery.bset if int(item["grid"]) in wanted]


def write_reduced_delivery(delivery: Delivery, reduced: ReducedModel, out_dir: str | Path) -> Path:
    """Write reduced matrices, recovery transformations, and identity tables."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    names = ["mxx", "kxx", "tb"]
    matrices = [reduced.mass, reduced.stiffness, reduced.transform]
    if reduced.displacement_otm is not None:
        names.append("mug1")
        matrices.append(reduced.displacement_otm)
    if reduced.force_ltm is not None:
        names.append("mef1")
        matrices.append(reduced.force_ltm)
    if reduced.force_ltm_a is not None and reduced.force_ltm_d is not None:
        names.extend(["ltm_a", "ltm_d"])
        matrices.extend([reduced.force_ltm_a, reduced.force_ltm_d])
    names.append("phib")
    matrices.append(reduced.interface_basis)
    op4.write(directory / "reduced.op4", names, matrices, binary=True)
    identity = {
        "kind": "reduced",
        "delivery": str(Path(delivery.path).resolve()),
        "source": delivery.source,
        "original_a_set_order": delivery.a_set_order,
        "reduced_a_set_order": "Q-set, kept physical B-set, then interface modes",
        "bset": delivery.bset,
        "qset": delivery.qset,
        "reduced_coordinates": reduced.reduced_qset,
        "recovery": delivery.recovery,
        "load_points": [
            {
                "name": point.name,
                "grid": point.grid,
                "component": point.component,
                "where": point.where,
                "recovery_row": point.recovery_row,
            }
            for point in delivery.load_points
        ],
        "craig_bampton_dof": delivery.ndof,
        "reduced_dof": reduced.ndof,
        "interface_modes": reduced.n_interface_kept,
        "kept_physical_bset": [
            delivery.bset[int(index)] for index in reduced.kept_physical_indices
        ],
        "recovery_note": (
            "Physical B-set displacement is interface_basis times the interface-mode amplitudes, "
            "with any kept physical B-set degrees of freedom copied through. "
            "Interface force is the delivered load transformation applied to the expanded "
            "Craig-Bampton coordinates and accelerations."
        ),
    }
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    np.save(directory / "bset_indices.npy", delivery.bset_indices)
    return directory
