"""Write two plate Craig-Bampton deliveries that share one interface B-set.

Each plate is reduced on its own. The shared interface grids keep the same
IDs on both deliveries, so `modeset couple` can enforce B-set compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4

from proofs.bset_recovery.couple import _plate_matrices
from proofs.bset_recovery.load_points import grid_id
from proofs.bset_recovery.model import build_two_plate_model
from proofs.bset_recovery.reduce import _craig_bampton_component

ROOT = Path(__file__).resolve().parents[2]
LEFT_DIR = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
RIGHT_DIR = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"
NX_HALF = 24
NY = 16
N_MODES = 12


def _free_nodes(model, nodes: np.ndarray) -> list[int]:
    free = {int(dof) for dof in model.free}
    kept = []
    for node in nodes:
        if (2 * int(node) in free) or (2 * int(node) + 1 in free):
            kept.append(int(node))
    return kept


def _write_component(
    directory: Path,
    *,
    name: str,
    model,
    nodes: np.ndarray,
    n_modes: int,
    spoint0: int,
    load_points: list[dict],
) -> dict:
    stiff, mass, free_local = _plate_matrices(model, nodes, NX_HALF, NY)
    interface_full = np.array(
        [2 * int(node) + component for node in model.interface_nodes for component in (0, 1)],
        dtype=int,
    )
    local = {int(dof): i for i, dof in enumerate(free_local)}
    interface_local = np.array([local[int(dof)] for dof in interface_full], dtype=int)
    mass_cb, stiff_cb, transform = _craig_bampton_component(stiff, mass, interface_local, n_modes)
    n_qset = transform.shape[1] - interface_local.size
    bset = [
        {"grid": grid_id(int(node)), "component": component + 1}
        for node in model.interface_nodes
        for component in (0, 1)
    ]
    qset = [{"spoint": spoint0 + mode, "plate": name, "mode": mode + 1} for mode in range(n_qset)]
    recovery = []
    mug_rows = []
    for node in _free_nodes(model, nodes):
        for component in (0, 1):
            full = 2 * int(node) + component
            recovery.append({"grid": grid_id(int(node)), "component": component + 1})
            mug_rows.append(transform[local[full]])
    mug1 = np.vstack(mug_rows)
    force_ltm_a = np.asarray(mass[interface_local, :] @ transform)
    force_ltm_d = np.asarray(stiff[interface_local, :] @ transform)
    directory.mkdir(parents=True, exist_ok=True)
    op4.write(
        directory / f"{name}.op4",
        ["mxx", "kxx", "mug1", "ltm_a", "ltm_d"],
        [mass_cb, stiff_cb, mug1, force_ltm_a, force_ltm_d],
        binary=True,
        forms=[6, 6, 2, 2, 2],
    )
    for point in load_points:
        point["recovery_row"] = next(
            index
            for index, item in enumerate(recovery)
            if item["grid"] == point["grid"] and item["component"] == point["component"]
        )
    identity = {
        "source": f"generated {name} Craig-Bampton component from the two-plate model",
        "a_set_order": "Q-set, then B-set",
        "bset": bset,
        "qset": qset,
        "recovery": recovery,
        "load_points": load_points,
        "bset_indices": list(range(n_qset, n_qset + len(bset))),
        "bset_grid_xyz": {
            str(grid_id(int(node))): {
                "x": float(model.xy[int(node), 0]),
                "y": float(model.xy[int(node), 1]),
                "z": 0.0,
            }
            for node in model.interface_nodes
        },
    }
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    notice = (
        f"# {name} Craig-Bampton delivery\n\n"
        "This delivery is generated in this repository from one plate of the two-plate model.\n\n"
        "- Source: `proofs/bset_recovery` plate model\n"
        "- License: MIT, same as this repository\n"
        f"- B-set: {len(bset)} degrees of freedom\n"
        f"- Q-set: {n_qset} fixed-interface modes\n"
        "- A-set order in the OP4: Q-set, then B-set\n\n"
        "The interface grids match the other plate delivery, so the two models can be coupled on the physical B-set.\n"
    )
    (directory / "NOTICE.md").write_text(notice)
    return identity


def write_deliveries() -> tuple[dict, dict]:
    model = build_two_plate_model(nx_half=NX_HALF, ny=NY)
    nx = 2 * NX_HALF
    tip_node = (NY // 2) * (nx + 1) + nx
    interface_mid = int(model.interface_nodes[NY // 2])
    left = _write_component(
        LEFT_DIR,
        name="plate1",
        model=model,
        nodes=model.plate1_nodes,
        n_modes=N_MODES,
        spoint0=200001,
        load_points=[
            {
                "name": "interface",
                "grid": grid_id(interface_mid),
                "component": 2,
                "where": "B-set degree of freedom",
            }
        ],
    )
    right = _write_component(
        RIGHT_DIR,
        name="plate2",
        model=model,
        nodes=model.plate2_nodes,
        n_modes=N_MODES,
        spoint0=300001,
        load_points=[
            {
                "name": "tip",
                "grid": grid_id(tip_node),
                "component": 2,
                "where": "omitted interior degree of freedom",
            },
            {
                "name": "interface",
                "grid": grid_id(interface_mid),
                "component": 2,
                "where": "B-set degree of freedom",
            },
        ],
    )
    return left, right


def main() -> None:
    left, right = write_deliveries()
    print(json.dumps({"plate1_bset": len(left["bset"]), "plate2_bset": len(right["bset"])}, indent=2))


if __name__ == "__main__":
    main()
