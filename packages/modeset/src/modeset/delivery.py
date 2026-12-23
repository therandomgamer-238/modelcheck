"""Read a Craig-Bampton delivery and keep the identity tables."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyyeti import nastran
from pyyeti.nastran import op4


@dataclass(frozen=True)
class LoadPoint:
    """Grid and component where a force may be applied."""

    name: str
    grid: int
    component: int
    where: str
    recovery_row: int | None = None


@dataclass
class Delivery:
    """Craig-Bampton matrices, recovery transformations, and identities."""

    path: Path
    mass: np.ndarray
    stiffness: np.ndarray
    bset: list[dict]
    qset: list[dict]
    bset_indices: np.ndarray
    qset_indices: np.ndarray
    a_set_order: str
    load_points: list[LoadPoint] = field(default_factory=list)
    recovery: list[dict] = field(default_factory=list)
    grids: dict[int, dict] = field(default_factory=dict)
    displacement_otm: np.ndarray | None = None
    force_ltm: np.ndarray | None = None
    force_ltm_a: np.ndarray | None = None
    force_ltm_d: np.ndarray | None = None
    source: str = ""
    default_patch_grids: int | None = None
    default_load_residual: str | None = None

    @property
    def n_bset(self) -> int:
        return int(self.bset_indices.size)

    @property
    def n_qset(self) -> int:
        return int(self.qset_indices.size)

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])

    def bset_lookup(self) -> dict[tuple[int, int], int]:
        return {(int(item["grid"]), int(item["component"])): index for index, item in enumerate(self.bset)}

    def recovery_lookup(self) -> dict[tuple[int, int], int]:
        return {(int(item["grid"]), int(item["component"])): index for index, item in enumerate(self.recovery)}


def _matrix(store: dict, name: str) -> np.ndarray | None:
    if name not in store:
        return None
    value = store[name]
    matrix = value[0] if isinstance(value, tuple) else value
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or min(array.shape) <= 1:
        return None
    return array


def _find_one(directory: Path, suffixes: tuple[str, ...]) -> Path | None:
    matches = [path for path in directory.iterdir() if path.suffix.lower() in suffixes]
    if not matches:
        return None
    matches.sort()
    return matches[0]


def _qset_mass_normalized(mass: np.ndarray, indices: np.ndarray) -> bool:
    if indices.size == 0:
        return False
    block = mass[np.ix_(indices, indices)]
    diagonal = np.diag(block)
    off = block - np.diag(diagonal)
    return bool(np.allclose(diagonal, 1.0, atol=1.0e-5) and np.linalg.norm(off) < 1.0e-4)


def _detect_order(mass: np.ndarray, n_bset: int, n_qset: int, declared: str | None) -> str:
    if declared:
        text = declared.lower()
        if "q-set, then b-set" in text or text in {"qb", "q_then_b"}:
            return "q_then_b"
        if "b-set, then q-set" in text or text in {"bq", "b_then_q"}:
            return "b_then_q"
    ndof = mass.shape[0]
    if n_bset + n_qset != ndof:
        raise ValueError(f"B-set {n_bset} plus Q-set {n_qset} does not match A-set size {ndof}")
    b_then_q = _qset_mass_normalized(mass, np.arange(n_bset, ndof))
    q_then_b = _qset_mass_normalized(mass, np.arange(n_qset))
    if b_then_q and not q_then_b:
        return "b_then_q"
    if q_then_b and not b_then_q:
        return "q_then_b"
    if b_then_q:
        return "b_then_q"
    raise ValueError("could not tell whether the A-set is B-set then Q-set or Q-set then B-set")


def _indices_for_order(ndof: int, n_bset: int, n_qset: int, order: str) -> tuple[np.ndarray, np.ndarray]:
    if order == "b_then_q":
        return np.arange(n_bset), np.arange(n_bset, ndof)
    if order == "q_then_b":
        return np.arange(n_qset, ndof), np.arange(n_qset)
    raise ValueError(f"unknown A-set order {order}")


def _read_asm(path: Path) -> tuple[list[dict], list[dict], dict[int, dict]]:
    uset, _coords, bset_mask = nastran.asm2uset(path)
    bset_mask = np.asarray(bset_mask, dtype=bool)
    bset: list[dict] = []
    qset: list[dict] = []
    grids: dict[int, dict] = {}
    mode = 1
    for index, ((grid, dof), row) in enumerate(uset.iterrows()):
        grid = int(grid)
        dof = int(dof)
        xyz = {"x": float(row["x"]), "y": float(row["y"]), "z": float(row["z"])}
        if dof == 0:
            qset.append({"spoint": grid, "mode": mode})
            mode += 1
            continue
        grids.setdefault(grid, xyz)
        if bset_mask[index]:
            bset.append({"grid": grid, "component": dof})
    return bset, qset, grids


def _read_pch_recovery(path: Path) -> list[dict]:
    table = np.asarray(nastran.rddtipch(path, name="TUG1"), dtype=int)
    recovery = []
    for grid, component in table:
        recovery.append({"grid": int(grid), "component": int(component)})
    return recovery


def _load_points_from_identity(raw: list[dict], recovery: list[dict], bset: list[dict]) -> list[LoadPoint]:
    recovery_lookup = {(int(item["grid"]), int(item["component"])): index for index, item in enumerate(recovery)}
    bset_lookup = {(int(item["grid"]), int(item["component"])): index for index, item in enumerate(bset)}
    points = []
    for item in raw:
        grid = int(item["grid"])
        component = int(item["component"])
        recovery_row = item.get("recovery_row")
        if recovery_row is None:
            recovery_row = recovery_lookup.get((grid, component))
        where = item.get("where")
        if where is None:
            where = (
                "B-set degree of freedom"
                if (grid, component) in bset_lookup
                else "omitted interior degree of freedom"
            )
        points.append(
            LoadPoint(
                name=str(item.get("name", f"grid {grid} component {component}")),
                grid=grid,
                component=component,
                where=str(where),
                recovery_row=None if recovery_row is None else int(recovery_row),
            )
        )
    return points


def _grids_from_identity(identity: dict, bset: list[dict]) -> dict[int, dict]:
    grids: dict[int, dict] = {}
    raw = identity.get("bset_grid_xyz") or identity.get("grids") or {}
    for key, xyz in raw.items():
        grid = int(key)
        if isinstance(xyz, dict):
            grids[grid] = {"x": float(xyz["x"]), "y": float(xyz["y"]), "z": float(xyz.get("z", 0.0))}
        else:
            values = list(xyz)
            grids[grid] = {
                "x": float(values[0]),
                "y": float(values[1]),
                "z": float(values[2]) if len(values) > 2 else 0.0,
            }
    for item in bset:
        grids.setdefault(int(item["grid"]), {"x": 0.0, "y": 0.0, "z": 0.0})
    return grids


def read_delivery(path: str | Path) -> Delivery:
    """Read OP4, ASM, PCH, and identity tables from a delivery directory."""
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"delivery directory not found: {directory}")
    op4_path = _find_one(directory, (".op4",))
    if op4_path is None:
        raise FileNotFoundError(f"no OP4 file in {directory}")
    store = op4.load(op4_path)
    mass = _matrix(store, "mxx")
    stiffness = _matrix(store, "kxx")
    if mass is None or stiffness is None:
        raise ValueError(f"{op4_path} is missing mxx or kxx")
    if mass.shape != stiffness.shape or mass.shape[0] != mass.shape[1]:
        raise ValueError("mxx and kxx must be square and the same size")

    identity_path = directory / "identity.json"
    identity = json.loads(identity_path.read_text()) if identity_path.exists() else {}
    asm_path = _find_one(directory, (".asm",))
    pch_path = _find_one(directory, (".pch",))

    bset = list(identity.get("bset") or [])
    qset = list(identity.get("qset") or [])
    grids = _grids_from_identity(identity, bset) if identity else {}
    if (not bset or not qset) and asm_path is not None:
        asm_bset, asm_qset, asm_grids = _read_asm(asm_path)
        bset = bset or asm_bset
        qset = qset or asm_qset
        grids = grids or asm_grids
    if not bset or not qset:
        raise ValueError(f"{directory} has no B-set and Q-set identities")

    recovery = list(identity.get("recovery") or [])
    if not recovery and pch_path is not None:
        recovery = _read_pch_recovery(pch_path)

    order = _detect_order(mass, len(bset), len(qset), identity.get("a_set_order"))
    if identity.get("bset_indices"):
        bset_indices = np.asarray(identity["bset_indices"], dtype=int)
        qset_indices = np.setdiff1d(np.arange(mass.shape[0]), bset_indices)
    else:
        bset_indices, qset_indices = _indices_for_order(mass.shape[0], len(bset), len(qset), order)
    if bset_indices.size != len(bset) or qset_indices.size != len(qset):
        raise ValueError("identity tables do not match the A-set partition")

    load_points = _load_points_from_identity(list(identity.get("load_points") or []), recovery, bset)
    source = str(identity.get("source") or op4_path.name)
    default_patch = identity.get("default_patch_grids")
    default_residual = identity.get("default_load_residual")
    return Delivery(
        path=directory,
        mass=mass,
        stiffness=stiffness,
        bset=bset,
        qset=qset,
        bset_indices=bset_indices,
        qset_indices=qset_indices,
        a_set_order="B-set, then Q-set" if order == "b_then_q" else "Q-set, then B-set",
        load_points=load_points,
        recovery=recovery,
        grids=grids,
        displacement_otm=_matrix(store, "mug1"),
        force_ltm=_matrix(store, "mef1"),
        force_ltm_a=_matrix(store, "ltm_a"),
        force_ltm_d=_matrix(store, "ltm_d"),
        source=source,
        default_patch_grids=None if default_patch is None else int(default_patch),
        default_load_residual=None if default_residual in (None, "", False) else str(default_residual),
    )
