"""Couple two Craig-Bampton deliveries on a shared physical B-set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh

from modeset.delivery import Delivery, LoadPoint
from modeset.recover import project_load_point, recover_displacement, recover_force
from modeset.reduce import ReducedModel, reduce_bset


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


def match_bset(left: Delivery, right: Delivery) -> np.ndarray:
    """Map the right B-set onto the left B-set by grid and component."""
    if left.n_bset != right.n_bset:
        raise ValueError(f"B-set sizes differ: {left.n_bset} and {right.n_bset}")
    lookup = right.bset_lookup()
    mapped = []
    missing = []
    for item in left.bset:
        key = (int(item["grid"]), int(item["component"]))
        if key not in lookup:
            missing.append(key)
            continue
        mapped.append(lookup[key])
    if missing:
        preview = ", ".join(f"{grid}.{component}" for grid, component in missing[:6])
        raise ValueError(f"right delivery is missing B-set degrees of freedom: {preview}")
    mapped_index = np.asarray(mapped, dtype=int)
    if np.unique(mapped_index).size != mapped_index.size:
        raise ValueError("B-set map is not one-to-one")
    extra = right.n_bset - mapped_index.size
    if extra:
        raise ValueError("right delivery has B-set degrees of freedom that the left delivery does not name")
    return mapped_index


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


def assemble_craig_bampton(left: Delivery, right: Delivery) -> CoupledCraigBampton:
    """Join two deliveries by setting matched physical B-set displacements equal."""
    bset_map = match_bset(left, right)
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
    b = coupled.bset_slice
    mass_bb = coupled.mass[b, b]
    stiff_bb = coupled.stiffness[b, b]
    _values, modes = eigh(stiff_bb, mass_bb)
    n_keep = min(int(n_keep), modes.shape[1])
    return modes[:, :n_keep]


def _right_basis(basis: np.ndarray, bset_map: np.ndarray) -> np.ndarray:
    right = np.zeros_like(basis)
    right[bset_map, :] = basis
    return right


def couple_deliveries(left: Delivery, right: Delivery, n_keep: int) -> CoupledReducedModel:
    """Reduce both B-sets on the assembled interface basis and share those amplitudes."""
    physical = assemble_craig_bampton(left, right)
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
        raise ValueError("coupled reduction keeps the whole B-set in the interface modes")
    return np.asarray(reduced.mass, dtype=float), np.asarray(reduced.stiffness, dtype=float)


def expand_coupled_bset(coupled: CoupledReducedModel, q_red: np.ndarray) -> np.ndarray:
    """Physical B-set displacement from the shared interface-mode amplitudes."""
    q_red = np.asarray(q_red)
    n_modal = coupled.physical.n_qset_left + coupled.physical.n_qset_right
    return coupled.interface_basis @ q_red[n_modal:]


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
        "left_qset": coupled.physical.left.qset,
        "right_qset": coupled.physical.right.qset,
        "craig_bampton_dof": coupled.physical.ndof,
        "reduced_dof": coupled.ndof,
        "interface_modes": coupled.n_interface_kept,
        "recovery_note": (
            "Physical B-set displacement is the shared interface basis times the interface-mode amplitudes. "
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


def check_coupled_deliveries(left: Delivery, right: Delivery, n_keep: int) -> dict:
    """Compare the reduced coupled model with the physical Craig-Bampton assembly."""
    coupled = couple_deliveries(left, right, n_keep)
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
        "physical_frequencies_hz": physical_flex.tolist(),
        "reduced_frequencies_hz": reduced_flex.tolist(),
        "shared_interface_basis": True,
        "recovered_physical_bset": True,
        "recovered_interface_force": True,
    }
