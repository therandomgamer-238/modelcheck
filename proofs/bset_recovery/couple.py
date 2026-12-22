"""Couple two Craig-Bampton plates after each B-set has been reduced.

Each plate is reduced on its own physical B-set. The two sides are then
coupled by sharing the same interface-mode amplitudes, which keeps the
expanded physical interface displacement equal on both plates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from proofs.bset_recovery.model import _q4_ke_me, build_two_plate_model
from proofs.bset_recovery.reduce import (
    _craig_bampton_component,
    build_craig_bampton,
    characteristic_constraint_basis,
    harmonic_response,
)

OUT = Path(__file__).resolve().parent / "coupling_results.json"


def _plate_matrices(model, nodes: np.ndarray, nx_half: int, ny: int):
    nx = 2 * nx_half

    def nid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    quads = [
        [nid(ix, iy), nid(ix + 1, iy), nid(ix + 1, iy + 1), nid(ix, iy + 1)]
        for iy in range(ny)
        for ix in range(nx)
    ]
    node_set = {int(node) for node in nodes}
    free_full = {int(dof) for dof in model.free}
    ndof = 2 * model.xy.shape[0]
    rows: list[int] = []
    cols: list[int] = []
    kvals: list[float] = []
    mvals: list[float] = []
    for quad in quads:
        if not all(node in node_set for node in quad):
            continue
        ke, me = _q4_ke_me(model.xy[quad], 70.0e9, 0.33, 2700.0, 0.006)
        dofs = np.empty(8, dtype=int)
        dofs[0::2] = 2 * np.asarray(quad)
        dofs[1::2] = 2 * np.asarray(quad) + 1
        for a in range(8):
            for b in range(8):
                rows.append(int(dofs[a]))
                cols.append(int(dofs[b]))
                kvals.append(float(ke[a, b]))
                mvals.append(float(me[a, b]))
    stiffness = sparse.coo_matrix((kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    mass = sparse.coo_matrix((mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    local_free = np.array(
        [2 * int(node) + component for node in nodes for component in (0, 1) if (2 * int(node) + component) in free_full],
        dtype=int,
    )
    return stiffness[local_free][:, local_free], mass[local_free][:, local_free], local_free


def _assemble(mass_1, stiff_1, mass_2, stiff_2, n_1: int, n_2: int, n_interface: int):
    size = n_1 + n_2 + n_interface
    mass = np.zeros((size, size))
    stiff = np.zeros((size, size))
    mass[:n_1, :n_1] = mass_1[:n_1, :n_1]
    stiff[:n_1, :n_1] = stiff_1[:n_1, :n_1]
    mass[:n_1, n_1 + n_2 :] = mass_1[:n_1, n_1:]
    stiff[:n_1, n_1 + n_2 :] = stiff_1[:n_1, n_1:]
    mass[n_1 + n_2 :, :n_1] = mass_1[n_1:, :n_1]
    stiff[n_1 + n_2 :, :n_1] = stiff_1[n_1:, :n_1]
    mass[n_1 : n_1 + n_2, n_1 : n_1 + n_2] = mass_2[:n_2, :n_2]
    stiff[n_1 : n_1 + n_2, n_1 : n_1 + n_2] = stiff_2[:n_2, :n_2]
    mass[n_1 : n_1 + n_2, n_1 + n_2 :] = mass_2[:n_2, n_2:]
    stiff[n_1 : n_1 + n_2, n_1 + n_2 :] = stiff_2[:n_2, n_2:]
    mass[n_1 + n_2 :, n_1 : n_1 + n_2] = mass_2[n_2:, :n_2]
    stiff[n_1 + n_2 :, n_1 : n_1 + n_2] = stiff_2[n_2:, :n_2]
    mass[n_1 + n_2 :, n_1 + n_2 :] = mass_1[n_1:, n_1:] + mass_2[n_2:, n_2:]
    stiff[n_1 + n_2 :, n_1 + n_2 :] = stiff_1[n_1:, n_1:] + stiff_2[n_2:, n_2:]
    return 0.5 * (mass + mass.T), 0.5 * (stiff + stiff.T)


def _reduce_component(mass, stiff, n_modal: int, basis: np.ndarray):
    transform = np.zeros((n_modal + basis.shape[0], n_modal + basis.shape[1]))
    transform[:n_modal, :n_modal] = np.eye(n_modal)
    transform[n_modal:, n_modal:] = basis
    return transform.T @ mass @ transform, transform.T @ stiff @ transform, transform


def couple_reduced_plates(n_keep: int = 13, nx_half: int = 24, ny: int = 16) -> dict:
    model = build_two_plate_model(nx_half=nx_half, ny=ny)
    cb = build_craig_bampton(model, 12)
    basis = characteristic_constraint_basis(cb, n_keep)

    stiff_1, mass_1, free_1 = _plate_matrices(model, model.plate1_nodes, nx_half, ny)
    stiff_2, mass_2, free_2 = _plate_matrices(model, model.plate2_nodes, nx_half, ny)
    interface_full = np.array(
        [2 * int(node) + component for node in model.interface_nodes for component in (0, 1)],
        dtype=int,
    )
    local_1 = {int(dof): i for i, dof in enumerate(free_1)}
    local_2 = {int(dof): i for i, dof in enumerate(free_2)}
    interface_1 = np.array([local_1[int(dof)] for dof in interface_full])
    interface_2 = np.array([local_2[int(dof)] for dof in interface_full])

    _, _, transform_1 = _craig_bampton_component(stiff_1, mass_1, interface_1, 12)
    _, _, transform_2 = _craig_bampton_component(stiff_2, mass_2, interface_2, 12)
    n_1 = transform_1.shape[1] - interface_1.size
    n_2 = transform_2.shape[1] - interface_2.size
    mass_cb_1 = np.asarray(transform_1.T @ mass_1 @ transform_1)
    stiff_cb_1 = np.asarray(transform_1.T @ stiff_1 @ transform_1)
    mass_cb_2 = np.asarray(transform_2.T @ mass_2 @ transform_2)
    stiff_cb_2 = np.asarray(transform_2.T @ stiff_2 @ transform_2)

    mass_cb, stiff_cb = _assemble(
        mass_cb_1, stiff_cb_1, mass_cb_2, stiff_cb_2, n_1, n_2, interface_1.size
    )
    mass_red_1, stiff_red_1, reduce_1 = _reduce_component(mass_cb_1, stiff_cb_1, n_1, basis)
    mass_red_2, stiff_red_2, reduce_2 = _reduce_component(mass_cb_2, stiff_cb_2, n_2, basis)
    mass_red, stiff_red = _assemble(
        mass_red_1, stiff_red_1, mass_red_2, stiff_red_2, n_1, n_2, basis.shape[1]
    )

    physical_freq = np.sqrt(np.clip(eigh(stiff_cb, mass_cb, eigvals_only=True)[:8], 0.0, None)) / (2.0 * np.pi)
    reduced_freq = np.sqrt(np.clip(eigh(stiff_red, mass_red, eigvals_only=True)[:8], 0.0, None)) / (2.0 * np.pi)
    frequency_error = np.abs(reduced_freq - physical_freq) / physical_freq

    omega = 2.0 * np.pi * float(physical_freq[0])
    alpha = 2.0 * 0.01 * omega
    tip_full = int(model.free[model.tip_dof])
    force_2 = np.zeros(free_2.size)
    force_2[local_2[tip_full]] = 1.0
    force_cb_2 = transform_2.T @ force_2
    force_cb = np.zeros(mass_cb.shape[0])
    force_cb[n_1 : n_1 + n_2] = force_cb_2[:n_2]
    force_cb[n_1 + n_2 :] = force_cb_2[n_2:]
    force_red_2 = reduce_2.T @ force_cb_2
    force_red = np.zeros(mass_red.shape[0])
    force_red[n_1 : n_1 + n_2] = force_red_2[:n_2]
    force_red[n_1 + n_2 :] = force_red_2[n_2:]

    q_cb = harmonic_response(mass_cb, stiff_cb, force_cb, omega, alpha)
    q_red = harmonic_response(mass_red, stiff_red, force_red, omega, alpha)
    q_expanded = np.zeros(mass_cb.shape[0], dtype=complex)
    q_expanded[: n_1 + n_2] = q_red[: n_1 + n_2]
    q_expanded[n_1 + n_2 :] = basis @ q_red[n_1 + n_2 :]

    tip_local = local_2[tip_full]
    tip_cb = (transform_2 @ np.concatenate([q_cb[n_1 : n_1 + n_2], q_cb[n_1 + n_2 :]]))[tip_local]
    tip_red = (transform_2 @ np.concatenate([q_expanded[n_1 : n_1 + n_2], q_expanded[n_1 + n_2 :]]))[tip_local]

    def plate1_state(q: np.ndarray) -> np.ndarray:
        return np.concatenate([q[:n_1], q[n_1 + n_2 :]])

    force_ltm_a = np.asarray(mass_1[interface_1, :] @ transform_1)
    force_ltm_d = np.asarray(stiff_1[interface_1, :] @ transform_1)
    force_cb_if = force_ltm_a @ (-(omega**2) * plate1_state(q_cb)) + force_ltm_d @ plate1_state(q_cb)
    force_red_if = force_ltm_a @ (-(omega**2) * plate1_state(q_expanded)) + force_ltm_d @ plate1_state(q_expanded)
    net_cb = np.array([force_cb_if[0::2].sum(), force_cb_if[1::2].sum()])
    net_red = np.array([force_red_if[0::2].sum(), force_red_if[1::2].sum()])
    nodal_rel = np.abs(force_red_if - force_cb_if) / np.maximum(np.abs(force_cb_if), 1.0e-30)
    bset_rel = np.abs(q_expanded[n_1 + n_2 :] - q_cb[n_1 + n_2 :]) / np.maximum(
        np.abs(q_cb[n_1 + n_2 :]), 1.0e-30
    )

    return {
        "coupling": "each plate reduced on the same interface basis, then coupled by sharing those amplitudes",
        "physical_bset": int(interface_1.size),
        "reduced_interface_modes": int(basis.shape[1]),
        "physical_craig_bampton_dof": int(mass_cb.shape[0]),
        "coupled_reduced_dof": int(mass_red.shape[0]),
        "max_frequency_error": float(np.max(frequency_error)),
        "physical_frequencies_hz": physical_freq.tolist(),
        "reduced_frequencies_hz": reduced_freq.tolist(),
        "tip_displacement_relative_error": float(np.abs(tip_red - tip_cb) / np.abs(tip_cb)),
        "median_bset_displacement_error": float(np.median(bset_rel)),
        "median_nodal_force_error": float(np.median(nodal_rel)),
        "net_interface_force_relative_error": float(np.linalg.norm(net_red - net_cb) / np.linalg.norm(net_cb)),
        "recovered_bset_from_modes": int(basis.shape[1]),
    }


def main() -> None:
    result = couple_reduced_plates()
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
