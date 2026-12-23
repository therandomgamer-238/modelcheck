"""Couple two Craig-Bampton deliveries on a shared physical B-set."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh

from modeset.delivery import Delivery, LoadPoint
from modeset.recover import project_load_point, recover_displacement, recover_force
from modeset.reduce import ReducedModel, reduce_bset


@dataclass(frozen=True)
class BsetPair:
    """One left B-set degree of freedom paired with one right B-set degree of freedom."""

    left_grid: int
    left_component: int
    right_grid: int
    right_component: int

    def as_dict(self) -> dict[str, int]:
        return {
            "left_grid": self.left_grid,
            "left_component": self.left_component,
            "right_grid": self.right_grid,
            "right_component": self.right_component,
        }


@dataclass
class CoupledCraigBampton:
    """Two Craig-Bampton models assembled on one physical B-set."""

    mass: np.ndarray
    stiffness: np.ndarray
    left: Delivery
    right: Delivery
    bset_map: np.ndarray
    n_qset_left: int
    n_qset_right: int
    n_bset: int

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])

    @property
    def bset_slice(self) -> slice:
        start = self.n_qset_left + self.n_qset_right
        return slice(start, start + self.n_bset)


@dataclass
class CoupledReducedModel:
    """Coupled model after both B-sets share one interface basis."""

    mass: np.ndarray
    stiffness: np.ndarray
    physical: CoupledCraigBampton
    left_reduced: ReducedModel
    right_reduced: ReducedModel
    interface_basis: np.ndarray
    n_interface_kept: int

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])


def _as_int(value, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"B-set map {field} must be an integer, got {value!r}") from exc


def _pair_from_mapping(raw: dict) -> BsetPair:
    left_grid = raw.get("left_grid", raw.get("left"))
    right_grid = raw.get("right_grid", raw.get("right"))
    if isinstance(left_grid, dict):
        left_component = left_grid.get("component", raw.get("left_component", raw.get("component")))
        left_grid = left_grid.get("grid")
    else:
        left_component = raw.get("left_component", raw.get("component"))
    if isinstance(right_grid, dict):
        right_component = right_grid.get("component", raw.get("right_component", raw.get("component")))
        right_grid = right_grid.get("grid")
    else:
        right_component = raw.get("right_component", raw.get("component"))
    if left_grid is None or right_grid is None:
        raise ValueError("each B-set map pair needs left and right grid IDs")
    if left_component is None or right_component is None:
        raise ValueError("each B-set map pair needs left and right components")
    return BsetPair(
        left_grid=_as_int(left_grid, "left_grid"),
        left_component=_as_int(left_component, "left_component"),
        right_grid=_as_int(right_grid, "right_grid"),
        right_component=_as_int(right_component, "right_component"),
    )


def _pairs_from_grid_map(grid_map: dict) -> list[dict]:
    pairs = []
    for left_grid, right_grid in grid_map.items():
        pairs.append({"left_grid": left_grid, "right_grid": right_grid, "grid_only": True})
    return pairs


def _expand_grid_pairs(left: Delivery, right: Delivery, raw_pairs: list[dict]) -> list[BsetPair]:
    left_lookup = left.bset_lookup()
    right_lookup = right.bset_lookup()
    left_components: dict[int, set[int]] = {}
    right_components: dict[int, set[int]] = {}
    for grid, component in left_lookup:
        left_components.setdefault(grid, set()).add(component)
    for grid, component in right_lookup:
        right_components.setdefault(grid, set()).add(component)
    expanded: list[BsetPair] = []
    for raw in raw_pairs:
        if not raw.get("grid_only"):
            expanded.append(_pair_from_mapping(raw))
            continue
        left_grid = _as_int(raw["left_grid"], "left_grid")
        right_grid = _as_int(raw["right_grid"], "right_grid")
        components = sorted(left_components.get(left_grid, set()) & right_components.get(right_grid, set()))
        if not components:
            raise ValueError(
                f"B-set map grids {left_grid} and {right_grid} share no common B-set components"
            )
        for component in components:
            expanded.append(
                BsetPair(
                    left_grid=left_grid,
                    left_component=component,
                    right_grid=right_grid,
                    right_component=component,
                )
            )
    return expanded


def _normalize_map_entry(item) -> BsetPair | dict:
    if isinstance(item, BsetPair):
        return item
    if not isinstance(item, dict):
        raise ValueError("each B-set map pair must be an object")
    if item.get("grid_only"):
        return item
    if item.get("component") is None and item.get("left_component") is None and item.get("right_component") is None:
        left_grid = item.get("left_grid", item.get("left"))
        right_grid = item.get("right_grid", item.get("right"))
        if isinstance(left_grid, dict) or isinstance(right_grid, dict):
            return _pair_from_mapping(item)
        return {"left_grid": left_grid, "right_grid": right_grid, "grid_only": True}
    return _pair_from_mapping(item)


def parse_bset_map(raw) -> list[BsetPair] | list[dict]:
    """Parse a B-set map from JSON-ready data.

    Grid-only maps stay unexpanded until both deliveries are known.
    """
    if raw is None:
        raise ValueError("B-set map is empty")
    if isinstance(raw, list):
        return [_normalize_map_entry(item) for item in raw]
    if not isinstance(raw, dict):
        raise ValueError("B-set map must be a JSON object or a list of pairs")
    if "pairs" in raw:
        return parse_bset_map(raw["pairs"])
    if "grids" in raw:
        return _pairs_from_grid_map(raw["grids"])
    if raw and all(str(key).isdigit() or isinstance(key, int) for key in raw):
        return _pairs_from_grid_map(raw)
    raise ValueError("B-set map needs a pairs list or a grids map")


def load_bset_map(path: str | Path) -> list[BsetPair] | list[dict]:
    """Read a B-set map from JSON or CSV."""
    map_path = Path(path)
    if not map_path.exists():
        raise FileNotFoundError(f"B-set map not found: {map_path}")
    suffix = map_path.suffix.lower()
    if suffix == ".csv":
        with map_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"{map_path} has no B-set map rows")
        if "component" in rows[0] or "left_component" in rows[0]:
            return [_pair_from_mapping(row) for row in rows]
        return [
            {
                "left_grid": row.get("left_grid", row.get("left")),
                "right_grid": row.get("right_grid", row.get("right")),
                "grid_only": True,
            }
            for row in rows
        ]
    return parse_bset_map(json.loads(map_path.read_text()))


def identity_bset_pairs(left: Delivery, right: Delivery) -> list[BsetPair]:
    """Pair B-set degrees of freedom that already share grid and component IDs."""
    lookup = right.bset_lookup()
    pairs = []
    missing = []
    for item in left.bset:
        key = (int(item["grid"]), int(item["component"]))
        if key not in lookup:
            missing.append(key)
            continue
        pairs.append(
            BsetPair(
                left_grid=key[0],
                left_component=key[1],
                right_grid=key[0],
                right_component=key[1],
            )
        )
    if missing:
        preview = ", ".join(f"{grid}.{component}" for grid, component in missing[:6])
        raise ValueError(
            "right delivery is missing B-set degrees of freedom: "
            f"{preview}. Pass a B-set map when the two deliveries do not share grid IDs"
        )
    return pairs


def resolve_bset_pairs(
    left: Delivery,
    right: Delivery,
    bset_map: str | Path | list | dict | None = None,
) -> list[BsetPair]:
    """Return the left-to-right B-set pairs used to enforce displacement compatibility."""
    if bset_map is None:
        pairs = identity_bset_pairs(left, right)
    else:
        parsed = parse_bset_map_or_load(bset_map)
        raw_pairs = [pair.as_dict() if isinstance(pair, BsetPair) else pair for pair in parsed]
        pairs = _expand_grid_pairs(left, right, raw_pairs)
    return pairs


def parse_bset_map_or_load(bset_map: str | Path | list | dict) -> list[BsetPair] | list[dict]:
    if isinstance(bset_map, (str, Path)):
        return load_bset_map(bset_map)
    return parse_bset_map(bset_map)


def match_bset(
    left: Delivery,
    right: Delivery,
    bset_map: str | Path | list | dict | None = None,
) -> np.ndarray:
    """Map the right B-set onto the left B-set by shared IDs or an explicit map."""
    if left.n_bset != right.n_bset:
        raise ValueError(f"B-set sizes differ: {left.n_bset} and {right.n_bset}")
    pairs = resolve_bset_pairs(left, right, bset_map)
    left_lookup = left.bset_lookup()
    right_lookup = right.bset_lookup()
    mapped = np.full(left.n_bset, -1, dtype=int)
    used_right: set[int] = set()
    for pair in pairs:
        left_key = (pair.left_grid, pair.left_component)
        right_key = (pair.right_grid, pair.right_component)
        if left_key not in left_lookup:
            raise ValueError(f"left delivery has no B-set degree of freedom {left_key[0]}.{left_key[1]}")
        if right_key not in right_lookup:
            raise ValueError(f"right delivery has no B-set degree of freedom {right_key[0]}.{right_key[1]}")
        left_index = left_lookup[left_key]
        right_index = right_lookup[right_key]
        if mapped[left_index] != -1:
            raise ValueError("B-set map is not one-to-one")
        if right_index in used_right:
            raise ValueError("B-set map is not one-to-one")
        mapped[left_index] = right_index
        used_right.add(right_index)
    missing_left = int(np.sum(mapped < 0))
    extra_right = right.n_bset - len(used_right)
    if missing_left or extra_right:
        raise ValueError(
            "B-set map must pair every left and right B-set degree of freedom; "
            f"{missing_left} left and {extra_right} right degrees of freedom are unpaired"
        )
    return mapped


def bset_pairs_from_index_map(left: Delivery, right: Delivery, bset_map: np.ndarray) -> list[BsetPair]:
    """Rebuild grid and component pairs from a right-index map in left B-set order."""
    pairs = []
    for left_index, right_index in enumerate(np.asarray(bset_map, dtype=int)):
        left_item = left.bset[left_index]
        right_item = right.bset[int(right_index)]
        pairs.append(
            BsetPair(
                left_grid=int(left_item["grid"]),
                left_component=int(left_item["component"]),
                right_grid=int(right_item["grid"]),
                right_component=int(right_item["component"]),
            )
        )
    return pairs


def _qb_blocks(delivery: Delivery, bset_order: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    bset = delivery.bset_indices if bset_order is None else delivery.bset_indices[bset_order]
    order = np.concatenate([delivery.qset_indices, bset])
    mass = np.asarray(delivery.mass[np.ix_(order, order)], dtype=float)
    stiff = np.asarray(delivery.stiffness[np.ix_(order, order)], dtype=float)
    return mass, stiff


def _assemble(left_mass, left_stiff, right_mass, right_stiff, n_left: int, n_right: int, n_bset: int):
    size = n_left + n_right + n_bset
    mass = np.zeros((size, size))
    stiff = np.zeros((size, size))
    mass[:n_left, :n_left] = left_mass[:n_left, :n_left]
    stiff[:n_left, :n_left] = left_stiff[:n_left, :n_left]
    mass[:n_left, n_left + n_right :] = left_mass[:n_left, n_left:]
    stiff[:n_left, n_left + n_right :] = left_stiff[:n_left, n_left:]
    mass[n_left + n_right :, :n_left] = left_mass[n_left:, :n_left]
    stiff[n_left + n_right :, :n_left] = left_stiff[n_left:, :n_left]
    mass[n_left : n_left + n_right, n_left : n_left + n_right] = right_mass[:n_right, :n_right]
    stiff[n_left : n_left + n_right, n_left : n_left + n_right] = right_stiff[:n_right, :n_right]
    mass[n_left : n_left + n_right, n_left + n_right :] = right_mass[:n_right, n_right:]
    stiff[n_left : n_left + n_right, n_left + n_right :] = right_stiff[:n_right, n_right:]
    mass[n_left + n_right :, n_left : n_left + n_right] = right_mass[n_right:, :n_right]
    stiff[n_left + n_right :, n_left : n_left + n_right] = right_stiff[n_right:, :n_right]
    mass[n_left + n_right :, n_left + n_right :] = left_mass[n_left:, n_left:] + right_mass[n_right:, n_right:]
    stiff[n_left + n_right :, n_left + n_right :] = left_stiff[n_left:, n_left:] + right_stiff[n_right:, n_right:]
    return 0.5 * (mass + mass.T), 0.5 * (stiff + stiff.T)


def assemble_craig_bampton(
    left: Delivery,
    right: Delivery,
    bset_map: str | Path | list | dict | None = None,
) -> CoupledCraigBampton:
    """Join two deliveries by setting matched physical B-set displacements equal."""
    bset_map = match_bset(left, right, bset_map)
    left_mass, left_stiff = _qb_blocks(left)
    right_mass, right_stiff = _qb_blocks(right, bset_map)
    mass, stiff = _assemble(
        left_mass,
        left_stiff,
        right_mass,
        right_stiff,
        left.n_qset,
        right.n_qset,
        left.n_bset,
    )
    return CoupledCraigBampton(
        mass=mass,
        stiffness=stiff,
        left=left,
        right=right,
        bset_map=bset_map,
        n_qset_left=left.n_qset,
        n_qset_right=right.n_qset,
        n_bset=left.n_bset,
    )


def assembled_interface_basis(coupled: CoupledCraigBampton, n_keep: int) -> np.ndarray:
    """Characteristic constraint modes of the assembled physical B-set."""
    if n_keep < 1:
        raise ValueError("keep at least one interface mode")
    if int(n_keep) >= coupled.n_bset:
        raise ValueError(
            "coupled reduction keeps fewer interface modes than the physical B-set; "
            f"got {n_keep} modes for a {coupled.n_bset} degree-of-freedom B-set"
        )
    b = coupled.bset_slice
    mass_bb = coupled.mass[b, b]
    stiff_bb = coupled.stiffness[b, b]
    _values, modes = eigh(stiff_bb, mass_bb)
    n_keep = min(int(n_keep), modes.shape[1])
    if n_keep >= coupled.n_bset:
        raise ValueError("assembled interface basis did not reduce the physical B-set")
    return modes[:, :n_keep]


def _right_basis(basis: np.ndarray, bset_map: np.ndarray) -> np.ndarray:
    right = np.zeros_like(basis)
    right[bset_map, :] = basis
    return right


def couple_deliveries(
    left: Delivery,
    right: Delivery,
    n_keep: int,
    bset_map: str | Path | list | dict | None = None,
) -> CoupledReducedModel:
    """Reduce both B-sets on the assembled interface basis and share those amplitudes."""
    physical = assemble_craig_bampton(left, right, bset_map)
    basis = assembled_interface_basis(physical, n_keep)
    left_reduced = reduce_bset(left, n_keep, basis=basis)
    right_reduced = reduce_bset(right, n_keep, basis=_right_basis(basis, physical.bset_map))
    left_mass, left_stiff = _reduced_qb(left, left_reduced)
    right_mass, right_stiff = _reduced_qb(right, right_reduced, physical.bset_map)
    mass, stiff = _assemble(
        left_mass,
        left_stiff,
        right_mass,
        right_stiff,
        left.n_qset,
        right.n_qset,
        basis.shape[1],
    )
    return CoupledReducedModel(
        mass=mass,
        stiffness=stiff,
        physical=physical,
        left_reduced=left_reduced,
        right_reduced=right_reduced,
        interface_basis=basis,
        n_interface_kept=int(basis.shape[1]),
    )


def _reduced_qb(
    delivery: Delivery,
    reduced: ReducedModel,
    bset_order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reduced matrices in Q-set, then interface-mode order."""
    if reduced.kept_physical_indices.size:
        raise ValueError("coupled reduction represents the B-set with shared interface modes")
    if reduced.n_interface_kept >= delivery.n_bset:
        raise ValueError("coupled reduction keeps fewer interface modes than the physical B-set")
    return np.asarray(reduced.mass, dtype=float), np.asarray(reduced.stiffness, dtype=float)


def expand_coupled_bset(coupled: CoupledReducedModel, q_red: np.ndarray) -> np.ndarray:
    """Physical B-set displacement from the shared interface-mode amplitudes."""
    q_red = np.asarray(q_red)
    n_modal = coupled.physical.n_qset_left + coupled.physical.n_qset_right
    n_modes = coupled.n_interface_kept
    return coupled.interface_basis @ q_red[n_modal : n_modal + n_modes]


def mapped_right_bset(coupled: CoupledCraigBampton | CoupledReducedModel, right_bset: np.ndarray) -> np.ndarray:
    """Right physical B-set displacement in left B-set order."""
    physical = coupled.physical if isinstance(coupled, CoupledReducedModel) else coupled
    return np.asarray(right_bset)[np.asarray(physical.bset_map, dtype=int)]


def bset_compatibility_error(
    coupled: CoupledReducedModel,
    q_red: np.ndarray,
) -> float:
    """Maximum physical B-set displacement mismatch after the map is applied."""
    expanded = expand_coupled_sides(coupled, q_red)
    left = coupled.physical.left
    right = coupled.physical.right
    left_bset = expanded["left_cb"][left.bset_indices]
    right_bset = mapped_right_bset(coupled, expanded["right_cb"][right.bset_indices])
    return float(np.max(np.abs(left_bset - right_bset)))


def component_state(
    delivery: Delivery,
    q_modal: np.ndarray,
    bset_displacement: np.ndarray,
    bset_order: np.ndarray | None = None,
) -> np.ndarray:
    """Craig-Bampton coordinates for one delivery from modal amplitudes and physical B-set motion."""
    q_cb = np.zeros(delivery.ndof, dtype=q_modal.dtype)
    q_cb[delivery.qset_indices] = np.asarray(q_modal)
    bset = np.asarray(bset_displacement)
    if bset_order is not None:
        ordered = np.zeros(delivery.n_bset, dtype=bset.dtype)
        ordered[bset_order] = bset
        bset = ordered
    q_cb[delivery.bset_indices] = bset
    return q_cb


def recover_coupled_force(
    coupled: CoupledReducedModel,
    q_red: np.ndarray,
    q_red_ddot: np.ndarray | None = None,
    *,
    side: str = "left",
) -> np.ndarray:
    """Physical interface force on one side after the coupled reduced solve."""
    q_red = np.asarray(q_red)
    n_left = coupled.physical.n_qset_left
    n_right = coupled.physical.n_qset_right
    bset = expand_coupled_bset(coupled, q_red)
    if q_red_ddot is None:
        bset_ddot = None
        q_ddot = None
    else:
        q_red_ddot = np.asarray(q_red_ddot)
        bset_ddot = expand_coupled_bset(coupled, q_red_ddot)
        q_ddot = q_red_ddot
    if side == "left":
        delivery = coupled.physical.left
        q_cb = component_state(delivery, q_red[:n_left], bset)
        q_cb_ddot = None if q_ddot is None else component_state(delivery, q_ddot[:n_left], bset_ddot)
    elif side == "right":
        delivery = coupled.physical.right
        q_cb = component_state(delivery, q_red[n_left : n_left + n_right], bset, coupled.physical.bset_map)
        q_cb_ddot = (
            None
            if q_ddot is None
            else component_state(delivery, q_ddot[n_left : n_left + n_right], bset_ddot, coupled.physical.bset_map)
        )
    else:
        raise ValueError("side must be 'left' or 'right'")
    return recover_force(delivery, q_cb, q_cb_ddot)


def _right_bset_in_left_order(force_bset: np.ndarray, bset_map: np.ndarray) -> np.ndarray:
    return np.asarray(force_bset)[np.asarray(bset_map, dtype=int)]


def project_coupled_load(
    coupled: CoupledReducedModel,
    point: LoadPoint,
    *,
    side: str,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Project a physical load-point force onto the coupled reduced coordinates."""
    n_left = coupled.physical.n_qset_left
    n_right = coupled.physical.n_qset_right
    force_red = np.zeros(coupled.ndof, dtype=float)
    if side == "left":
        delivery = coupled.physical.left
        force_cb = project_load_point(delivery, point, amplitude=amplitude)
        force_red[:n_left] = force_cb[delivery.qset_indices]
        bset_force = force_cb[delivery.bset_indices]
    elif side == "right":
        delivery = coupled.physical.right
        force_cb = project_load_point(delivery, point, amplitude=amplitude)
        force_red[n_left : n_left + n_right] = force_cb[delivery.qset_indices]
        bset_force = _right_bset_in_left_order(force_cb[delivery.bset_indices], coupled.physical.bset_map)
    else:
        raise ValueError("side must be 'left' or 'right'")
    force_red[n_left + n_right :] = coupled.interface_basis.T @ np.asarray(bset_force, dtype=float)
    return force_red


def project_physical_coupled_load(
    coupled: CoupledCraigBampton,
    point: LoadPoint,
    *,
    side: str,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Project a physical load-point force onto the assembled Craig-Bampton coordinates."""
    force = np.zeros(coupled.ndof, dtype=float)
    if side == "left":
        delivery = coupled.left
        force_cb = project_load_point(delivery, point, amplitude=amplitude)
        force[: coupled.n_qset_left] = force_cb[delivery.qset_indices]
        force[coupled.bset_slice] = force_cb[delivery.bset_indices]
    elif side == "right":
        delivery = coupled.right
        force_cb = project_load_point(delivery, point, amplitude=amplitude)
        start = coupled.n_qset_left
        force[start : start + coupled.n_qset_right] = force_cb[delivery.qset_indices]
        force[coupled.bset_slice] = _right_bset_in_left_order(
            force_cb[delivery.bset_indices], coupled.bset_map
        )
    else:
        raise ValueError("side must be 'left' or 'right'")
    return force


def expand_coupled_sides(
    coupled: CoupledReducedModel,
    q_red: np.ndarray,
) -> dict[str, np.ndarray]:
    """Expand coupled reduced coordinates to physical B-set motion and each Craig-Bampton state."""
    q_red = np.asarray(q_red)
    n_left = coupled.physical.n_qset_left
    n_right = coupled.physical.n_qset_right
    bset = expand_coupled_bset(coupled, q_red)
    left_cb = component_state(coupled.physical.left, q_red[:n_left], bset)
    right_cb = component_state(
        coupled.physical.right,
        q_red[n_left : n_left + n_right],
        bset,
        coupled.physical.bset_map,
    )
    return {"bset": bset, "left_cb": left_cb, "right_cb": right_cb}


def recover_coupled_sides(
    coupled: CoupledReducedModel,
    q_red: np.ndarray,
    q_red_ddot: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Recover physical B-set displacement, side displacements, and interface force."""
    expanded = expand_coupled_sides(coupled, q_red)
    if q_red_ddot is None:
        left_ddot = None
        right_ddot = None
    else:
        expanded_ddot = expand_coupled_sides(coupled, q_red_ddot)
        left_ddot = expanded_ddot["left_cb"]
        right_ddot = expanded_ddot["right_cb"]
    left = coupled.physical.left
    right = coupled.physical.right
    return {
        "bset": expanded["bset"],
        "left_cb": expanded["left_cb"],
        "right_cb": expanded["right_cb"],
        "left_displacement": recover_displacement(left, expanded["left_cb"]),
        "right_displacement": recover_displacement(right, expanded["right_cb"]),
        "left_force": recover_force(left, expanded["left_cb"], left_ddot),
        "right_force": recover_force(right, expanded["right_cb"], right_ddot),
    }


def write_coupled_delivery(coupled: CoupledReducedModel, out_dir: str | Path) -> Path:
    """Write the coupled reduced matrices, shared basis, and identity tables."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    op4.write(
        directory / "coupled.op4",
        ["mxx", "kxx", "phib"],
        [coupled.mass, coupled.stiffness, coupled.interface_basis],
        binary=True,
    )
    identity = {
        "kind": "coupled",
        "left": str(Path(coupled.physical.left.path).resolve()),
        "right": str(Path(coupled.physical.right.path).resolve()),
        "coupling": "matched physical B-set, then one shared interface basis",
        "bset": coupled.physical.left.bset,
        "bset_map_right": coupled.physical.bset_map.tolist(),
        "bset_pairs": [
            pair.as_dict()
            for pair in bset_pairs_from_index_map(
                coupled.physical.left, coupled.physical.right, coupled.physical.bset_map
            )
        ],
        "left_qset": coupled.physical.left.qset,
        "right_qset": coupled.physical.right.qset,
        "craig_bampton_dof": coupled.physical.ndof,
        "reduced_dof": coupled.ndof,
        "physical_bset": coupled.physical.n_bset,
        "interface_modes": coupled.n_interface_kept,
        "reduced_below_full_bset": coupled.n_interface_kept < coupled.physical.n_bset,
        "recovery_note": (
            "Physical B-set displacement is the shared interface basis times the interface-mode amplitudes. "
            "The B-set map sets left and right physical interface displacements equal. "
            "Interface force on each side is that delivery's load transformation applied to the expanded "
            "Craig-Bampton coordinates and accelerations."
        ),
    }
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    return directory


def _relative(reference: np.ndarray, value: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value - reference) / denom)


def check_coupled_deliveries(
    left: Delivery,
    right: Delivery,
    n_keep: int,
    bset_map: str | Path | list | dict | None = None,
) -> dict:
    """Compare the reduced coupled model with the physical Craig-Bampton assembly."""
    coupled = couple_deliveries(left, right, n_keep, bset_map)
    physical = coupled.physical
    n_compare = min(8, physical.ndof, coupled.ndof)
    physical_hz = np.sqrt(np.clip(eigh(physical.stiffness, physical.mass, eigvals_only=True), 0.0, None)) / (
        2.0 * np.pi
    )
    reduced_hz = np.sqrt(np.clip(eigh(coupled.stiffness, coupled.mass, eigvals_only=True), 0.0, None)) / (2.0 * np.pi)
    physical_flex = physical_hz[physical_hz > 1.0][:n_compare]
    reduced_flex = reduced_hz[reduced_hz > 1.0][: physical_flex.size]
    frequency_error = np.abs(reduced_flex - physical_flex) / physical_flex

    _physical_vals, physical_modes = eigh(physical.stiffness, physical.mass)
    _reduced_vals, reduced_modes = eigh(coupled.stiffness, coupled.mass)
    physical_flex_index = int(np.argmax(physical_hz > 1.0))
    reduced_flex_index = int(np.argmax(reduced_hz > 1.0))
    q_cb = physical_modes[:, physical_flex_index]
    q_red = reduced_modes[:, reduced_flex_index]
    bset_physical = q_cb[physical.bset_slice]
    bset_reduced = expand_coupled_bset(coupled, q_red)
    if np.vdot(bset_physical, bset_reduced).real < 0.0:
        q_red = -q_red
        bset_reduced = -bset_reduced
    omega = 2.0 * np.pi * float(physical_flex[0])
    q_cb_ddot = -(omega**2) * q_cb
    q_red_ddot = -(omega**2) * q_red

    left_state = component_state(left, q_cb[: physical.n_qset_left], bset_physical)
    left_state_ddot = component_state(left, q_cb_ddot[: physical.n_qset_left], q_cb_ddot[physical.bset_slice])
    force_left_physical = recover_force(left, left_state, left_state_ddot)
    force_left_reduced = recover_coupled_force(coupled, q_red, q_red_ddot, side="left")
    right_state = component_state(
        right,
        q_cb[physical.n_qset_left : physical.n_qset_left + physical.n_qset_right],
        bset_physical,
        physical.bset_map,
    )
    right_state_ddot = component_state(
        right,
        q_cb_ddot[physical.n_qset_left : physical.n_qset_left + physical.n_qset_right],
        q_cb_ddot[physical.bset_slice],
        physical.bset_map,
    )
    force_right_physical = recover_force(right, right_state, right_state_ddot)
    force_right_reduced = recover_coupled_force(coupled, q_red, q_red_ddot, side="right")
    compatibility = bset_compatibility_error(coupled, q_red)

    max_frequency_error = float(np.max(frequency_error))
    bset_error = _relative(bset_physical, bset_reduced)
    left_force_error = _relative(force_left_physical, force_left_reduced)
    right_force_error = _relative(force_right_physical, force_right_reduced)
    left_net_physical = np.array([force_left_physical[0::2].sum(), force_left_physical[1::2].sum()])
    left_net_reduced = np.array([force_left_reduced[0::2].sum(), force_left_reduced[1::2].sum()])
    net_left = _relative(left_net_physical, left_net_reduced)
    passed = (
        max_frequency_error <= 0.01
        and bset_error <= 0.05
        and left_force_error <= 0.10
        and right_force_error <= 0.10
        and coupled.ndof < physical.ndof
        and coupled.n_interface_kept < physical.n_bset
        and compatibility <= 1.0e-10
    )
    return {
        "passed": passed,
        "left": str(left.path),
        "right": str(right.path),
        "physical_bset": physical.n_bset,
        "interface_modes": coupled.n_interface_kept,
        "craig_bampton_dof": physical.ndof,
        "reduced_dof": coupled.ndof,
        "max_frequency_error": max_frequency_error,
        "bset_displacement_relative_error": bset_error,
        "left_force_relative_error": left_force_error,
        "right_force_relative_error": right_force_error,
        "left_net_force_relative_error": net_left,
        "bset_compatibility_error": compatibility,
        "physical_frequencies_hz": physical_flex.tolist(),
        "reduced_frequencies_hz": reduced_flex.tolist(),
        "shared_interface_basis": True,
        "reduced_below_full_bset": coupled.n_interface_kept < physical.n_bset,
        "recovered_physical_bset": True,
        "recovered_interface_force": True,
    }
