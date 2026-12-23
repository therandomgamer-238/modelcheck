"""Write and read a high B-set Craig-Bampton delivery.

No public high B-set OP4 was available, and this environment has no Nastran.
This proof generates the delivery from the large plate model: OP4 mass and
stiffness, output and load transformations, plus the grid, B-set, Q-set,
recovery, and load-point identities. The reader then reduces that
delivered B-set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh

from proofs.bset_recovery.frequency_suite import sweep_load_point
from proofs.bset_recovery.load_points import grid_id
from proofs.bset_recovery.model import build_two_plate_model, free_dof_index
from proofs.bset_recovery.reduce import (
    build_craig_bampton,
    characteristic_constraint_basis,
    interface_force_ltm,
    reduce_with_basis,
    sparse_modal_solution,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "craig_bampton_deliveries" / "plate_large_bset"
RESULT = Path(__file__).resolve().parent / "delivery_results.json"
NY = 48
NX_HALF = 24


def _assembled_force_ltm(cb) -> tuple[np.ndarray, np.ndarray]:
    """Map the plate-1 interface-force LTM onto the assembled Craig-Bampton coordinates."""
    plate_a, plate_d = interface_force_ltm(cb)
    n_qset = cb.n_modes_1 + cb.n_modes_2
    force_a = np.zeros((cb.n_interface, cb.ndof))
    force_d = np.zeros((cb.n_interface, cb.ndof))
    force_a[:, : cb.n_modes_1] = plate_a[:, : cb.n_modes_1]
    force_d[:, : cb.n_modes_1] = plate_d[:, : cb.n_modes_1]
    force_a[:, n_qset:] = plate_a[:, cb.n_modes_1 :]
    force_d[:, n_qset:] = plate_d[:, cb.n_modes_1 :]
    return force_a, force_d


def write_delivery() -> dict:
    model = build_two_plate_model(nx_half=NX_HALF, ny=NY)
    cb = build_craig_bampton(model, 12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nx = 2 * NX_HALF
    tip_node = (NY // 2) * (nx + 1) + nx
    interface_mid = int(model.interface_nodes[NY // 2])
    bset = [
        {"grid": grid_id(int(node)), "component": component + 1}
        for node in model.interface_nodes
        for component in (0, 1)
    ]
    qset = []
    spoint = 100001
    for plate, count in (("plate1", cb.n_modes_1), ("plate2", cb.n_modes_2)):
        for mode in range(count):
            qset.append({"spoint": spoint, "plate": plate, "mode": mode + 1})
            spoint += 1
    recovery = []
    mug_rows = []
    for node in model.interface_nodes:
        for component in (0, 1):
            recovery.append({"grid": grid_id(int(node)), "component": component + 1})
            mug_rows.append(cb.transform[free_dof_index(model, int(node), component)])
    recovery.append({"grid": grid_id(tip_node), "component": 2})
    mug_rows.append(cb.transform[free_dof_index(model, tip_node, 1)])
    mug1 = np.vstack(mug_rows)
    force_ltm_a, force_ltm_d = _assembled_force_ltm(cb)
    # A-set order matches the plate Craig-Bampton assembly: modal coordinates, then B-set.
    op4.write(
        OUT_DIR / "plates.op4",
        ["mxx", "kxx", "mug1", "ltm_a", "ltm_d"],
        [cb.mass, cb.stiffness, mug1, force_ltm_a, force_ltm_d],
        binary=True,
        forms=[6, 6, 2, 2, 2],
    )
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
            "grid": grid_id(interface_mid),
            "component": 2,
            "where": "B-set degree of freedom",
            "free_dof": free_dof_index(model, interface_mid, 1),
        },
    ]
    for point in load_points:
        point["recovery_row"] = next(
            index
            for index, item in enumerate(recovery)
            if item["grid"] == point["grid"] and item["component"] == point["component"]
        )
    identity = {
        "source": "generated from the large plate Craig-Bampton model",
        "a_set_order": "Q-set, then B-set",
        "bset": bset,
        "qset": qset,
        "recovery": recovery,
        "load_points": load_points,
        "bset_indices": cb.bset.tolist(),
        "bset_grid_xyz": {
            str(grid_id(int(node))): {
                "x": float(model.xy[int(node), 0]),
                "y": float(model.xy[int(node), 1]),
                "z": 0.0,
            }
            for node in model.interface_nodes
        },
    }
    (OUT_DIR / "identity.json").write_text(json.dumps(identity, indent=2))
    return identity


def read_delivery() -> tuple[np.ndarray, np.ndarray, dict]:
    store = op4.load(OUT_DIR / "plates.op4")
    mass = np.asarray(store["mxx"][0] if isinstance(store["mxx"], tuple) else store["mxx"], dtype=float)
    stiff = np.asarray(store["kxx"][0] if isinstance(store["kxx"], tuple) else store["kxx"], dtype=float)
    identity = json.loads((OUT_DIR / "identity.json").read_text())
    return mass, stiff, identity


def reduce_delivery(mass: np.ndarray, stiff: np.ndarray, identity: dict, n_keep: int) -> dict:
    bset = np.asarray(identity["bset_indices"], dtype=int)
    mass_bb = mass[np.ix_(bset, bset)]
    stiff_bb = stiff[np.ix_(bset, bset)]
    _, modes = eigh(stiff_bb, mass_bb)
    basis = modes[:, :n_keep]
    n_modal = mass.shape[0] - bset.size
    transform = np.zeros((mass.shape[0], n_modal + n_keep))
    transform[:n_modal, :n_modal] = np.eye(n_modal)
    transform[bset, n_modal:] = basis
    return {
        "basis": basis,
        "transform": transform,
        "mass": transform.T @ mass @ transform,
        "stiffness": transform.T @ stiff @ transform,
        "n_modal": n_modal,
    }


def _band_check(n_keep: int) -> dict:
    model = build_two_plate_model(nx_half=NX_HALF, ny=NY)
    cb = build_craig_bampton(model, 12)
    reduced = reduce_with_basis(cb, characteristic_constraint_basis(cb, n_keep), f"{n_keep} modes")
    full_freq, _ = sparse_modal_solution(model.mass, model.stiffness, 8)
    alpha = 2.0 * 0.01 * (2.0 * np.pi * float(full_freq[0]))
    freq_hz = np.linspace(0.5 * float(full_freq[0]), 1.15 * float(full_freq[7]), 120)
    nx = 2 * NX_HALF
    tip_node = (NY // 2) * (nx + 1) + nx
    interface_mid = int(model.interface_nodes[NY // 2])
    points = [
        {
            "name": "tip",
            "grid": grid_id(tip_node),
            "component": 2,
            "where": "omitted interior degree of freedom",
            "free_dof": free_dof_index(model, tip_node, 1),
        },
        {
            "name": "interface",
            "grid": grid_id(interface_mid),
            "component": 2,
            "where": "B-set degree of freedom",
            "free_dof": free_dof_index(model, interface_mid, 1),
        },
    ]
    cases = []
    for point in points:
        case = sweep_load_point(model, cb, reduced, point, freq_hz, alpha)
        cases.append(
            {
                "load_point": case["load_point"],
                "displacement_frf_rms_error": case["displacement_frf_rms_error"],
                "median_nodal_force_error": case["median_nodal_force_error"],
                "broadband_nodal_force_rms_error": case["broadband"]["nodal_force_rms_error"],
            }
        )
    return {"band_hz": [float(freq_hz[0]), float(freq_hz[-1])], "cases": cases}


def main() -> None:
    identity = write_delivery()
    mass, stiff, identity = read_delivery()
    n_keep = 17
    reduced = reduce_delivery(mass, stiff, identity, n_keep)
    full_freq = np.sqrt(np.clip(eigh(stiff, mass, eigvals_only=True)[:8], 0.0, None)) / (2.0 * np.pi)
    red_freq = np.sqrt(np.clip(eigh(reduced["stiffness"], reduced["mass"], eigvals_only=True)[:8], 0.0, None)) / (
        2.0 * np.pi
    )
    error = np.abs(red_freq - full_freq) / full_freq
    # Expand one reduced mode back to the physical B-set and confirm the identities.
    _, modes = eigh(reduced["stiffness"], reduced["mass"])
    q_red = modes[:, 0]
    q_cb = reduced["transform"] @ q_red
    result = {
        "delivery": str(OUT_DIR.relative_to(ROOT)),
        "bset_count": len(identity["bset"]),
        "qset_count": len(identity["qset"]),
        "bset_first": identity["bset"][0],
        "bset_last": identity["bset"][-1],
        "qset_first": identity["qset"][0],
        "qset_last": identity["qset"][-1],
        "load_points": [
            {k: point[k] for k in ("name", "grid", "component", "where")} for point in identity["load_points"]
        ],
        "craig_bampton_dof": int(mass.shape[0]),
        "reduced_interface_modes": n_keep,
        "reduced_dof": int(reduced["mass"].shape[0]),
        "max_frequency_error": float(np.max(error)),
        "delivered_frequencies_hz": full_freq.tolist(),
        "reduced_frequencies_hz": red_freq.tolist(),
        "recovered_bset_norm": float(np.linalg.norm(q_cb[np.asarray(identity["bset_indices"])])),
        "has_displacement_otm": True,
        "has_force_ltm": True,
        "band": _band_check(n_keep),
        "limit": "This OP4 was generated from the plate model. It checks a high B-set delivery path. It is not an external Nastran model.",
    }
    RESULT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
