"""Keep load-point identities through B-set reduction and recovery.

A load point is a grid and component where a force may be applied, in the
sense of a Nastran TLOAD. It may sit on the B-set or on an omitted interior
degree of freedom. After the B-set is reduced, the load is projected onto
the reduced coordinates, and the response is recovered at the same grid
and component.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proofs.bset_recovery.model import build_two_plate_model, free_dof_index
from proofs.bset_recovery.reduce import (
    build_craig_bampton,
    characteristic_constraint_basis,
    expand_reduced_state,
    harmonic_response,
    recover_interface_force,
    reduce_with_basis,
    sparse_modal_solution,
)

OUT = Path(__file__).resolve().parent / "load_point_results.json"


def grid_id(node: int) -> int:
    """Nastran-style grid ID. The plate mesh numbers nodes from zero."""
    return int(node) + 1


def build_identity(model, cb) -> dict:
    nx = 48
    ny = 16
    tip_node = (ny // 2) * (nx + 1) + nx
    interface_mid = model.interface_nodes[ny // 2]
    bset = [
        {"grid": grid_id(node), "component": component + 1}
        for node in model.interface_nodes
        for component in (0, 1)
    ]
    qset = []
    spoint = 100001
    for plate, count in (("plate1", cb.n_modes_1), ("plate2", cb.n_modes_2)):
        for mode in range(count):
            qset.append({"spoint": spoint, "plate": plate, "mode": mode + 1})
            spoint += 1
    load_points = [
        {
            "name": "tip",
            "grid": grid_id(tip_node),
            "component": 2,
            "where": "omitted interior degree of freedom",
            "free_dof": free_dof_index(model, tip_node, 1),
        },
        {
            "name": "interface",
            "grid": grid_id(int(interface_mid)),
            "component": 2,
            "where": "B-set degree of freedom",
            "free_dof": free_dof_index(model, int(interface_mid), 1),
        },
    ]
    return {"bset": bset, "qset": qset, "load_points": load_points}


def apply_and_recover(model, cb, reduced, load_point: dict, omega: float, alpha: float) -> dict:
    force = np.zeros(model.ndof_full)
    force[load_point["free_dof"]] = 1.0

    q_cb = harmonic_response(cb.mass, cb.stiffness, cb.transform.T @ force, omega, alpha)
    u_cb = cb.transform @ q_cb

    q_red = harmonic_response(reduced.mass, reduced.stiffness, reduced.transform.T @ force, omega, alpha)
    u_red = reduced.transform @ q_red
    q_cb_from_red = expand_reduced_state(reduced, cb, q_red)
    q_cb_ddot = -(omega**2) * q_cb_from_red

    return {
        "load_point": {k: load_point[k] for k in ("name", "grid", "component", "where")},
        "craig_bampton_displacement": {
            "real": float(np.real(u_cb[load_point["free_dof"]])),
            "imag": float(np.imag(u_cb[load_point["free_dof"]])),
        },
        "reduced_displacement": {
            "real": float(np.real(u_red[load_point["free_dof"]])),
            "imag": float(np.imag(u_red[load_point["free_dof"]])),
        },
        "displacement_relative_error": float(
            np.abs(u_red[load_point["free_dof"]] - u_cb[load_point["free_dof"]])
            / max(np.abs(u_cb[load_point["free_dof"]]), 1.0e-30)
        ),
        "interface_force_relative_error": float(
            np.linalg.norm(
                recover_interface_force(cb, q_cb_from_red, q_cb_ddot)
                - recover_interface_force(cb, q_cb, -(omega**2) * q_cb)
            )
            / max(np.linalg.norm(recover_interface_force(cb, q_cb, -(omega**2) * q_cb)), 1.0e-30)
        ),
    }


def main() -> None:
    model = build_two_plate_model()
    cb = build_craig_bampton(model, 12)
    basis = characteristic_constraint_basis(cb, 9)
    reduced = reduce_with_basis(cb, basis, "characteristic constraint, 9 modes")
    identity = build_identity(model, cb)

    full_freq, _ = sparse_modal_solution(model.mass, model.stiffness, 2)
    omega = 2.0 * np.pi * float(full_freq[0])
    alpha = 2.0 * 0.01 * omega

    cases = [apply_and_recover(model, cb, reduced, point, omega, alpha) for point in identity["load_points"]]
    result = {
        "meaning": "Load points are grid and component locations where a force may be applied.",
        "bset_count": len(identity["bset"]),
        "qset_count": len(identity["qset"]),
        "bset_first": identity["bset"][0],
        "bset_last": identity["bset"][-1],
        "qset_first": identity["qset"][0],
        "qset_last": identity["qset"][-1],
        "reduced_interface_modes": 9,
        "frequency_hz": float(full_freq[0]),
        "cases": cases,
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
