"""Checks for the B-set recovery proof on a small plate pair."""

from __future__ import annotations

import numpy as np

from proofs.bset_recovery.model import build_two_plate_model
from proofs.bset_recovery.reduce import (
    build_craig_bampton,
    characteristic_constraint_basis,
    expand_reduced_state,
    recover_interface_force,
    reduce_with_basis,
    sparse_modal_solution,
)


def test_craig_bampton_tracks_the_full_model_and_restores_the_bset():
    model = build_two_plate_model(nx_half=6, ny=4)
    full_freq, _ = sparse_modal_solution(model.mass, model.stiffness, 4)
    cb = build_craig_bampton(model, n_modes_each=6)
    from proofs.bset_recovery.reduce import modal_solution, pair_modes

    cb_freq, cb_modes = modal_solution(cb.mass, cb.stiffness, 4)
    physical = cb.transform @ cb_modes
    _, full_modes = sparse_modal_solution(model.mass, model.stiffness, 4)
    macs, pairing = pair_modes(full_modes, physical, 4)
    freq_error = np.abs(cb_freq[pairing] - full_freq) / full_freq
    assert np.max(freq_error) < 0.02
    assert np.min(macs) > 0.95

    basis = characteristic_constraint_basis(cb, cb.n_interface)
    reduced = reduce_with_basis(cb, basis, "all interface modes")
    q_red = np.linspace(0.1, 1.0, reduced.ndof)
    q_cb = expand_reduced_state(reduced, cb, q_red)
    assert np.allclose(q_cb[cb.bset], basis @ q_red[cb.ndof - cb.n_interface :])

    force = recover_interface_force(cb, q_cb, np.zeros_like(q_cb))
    assert force.shape == (cb.n_interface,)

    # Static interface force from the LTM must match the plate-1 residual
    # computed from the recovered physical displacement.
    from proofs.bset_recovery.reduce import _substructure_dofs

    u = cb.transform @ q_cb
    dofs1 = _substructure_dofs(model, model.plate1_nodes)
    local = {int(dof): i for i, dof in enumerate(dofs1)}
    b_local = np.array([local[int(dof)] for dof in cb.interface_full_dofs])
    residual = model.stiffness[dofs1][:, dofs1] @ u[dofs1]
    assert np.allclose(force, residual[b_local], rtol=1e-8, atol=1e-6)
