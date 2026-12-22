"""Read a real Nastran Craig-Bampton delivery and reduce its B-set.

The delivery is the pyYeti outboard external superelement: OP4 matrices,
assembly grids, B-set and Q-set identities, and recovery transformations.
Load points are grids where a force may be applied. The delivered deck has
no FORCE cards, so the check applies a unit force at one boundary grid and
one omitted interior grid, then recovers displacement and element force.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
OUT = Path(__file__).resolve().parent / "delivery_results.json"

BSET_GRIDS = (3, 11, 19, 27)
QSET_SPOINTS = tuple(range(1995001, 1995023))
RECOVERY_GRIDS = (
    1, 2, 3, 9, 10, 11, 17, 18, 19, 25, 26, 27,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
)


def _matrix(store: dict, name: str) -> np.ndarray:
    value = store[name]
    matrix = value[0] if isinstance(value, tuple) else value
    return np.asarray(matrix, dtype=float)


def load_delivery() -> dict:
    store = op4.load(DELIVERY / "outboard.op4")
    mass = _matrix(store, "mxx")
    stiffness = _matrix(store, "kxx")
    displacement_otm = _matrix(store, "mug1")
    element_force_ltm = _matrix(store, "mef1")
    n_bset = 6 * len(BSET_GRIDS)
    n_qset = len(QSET_SPOINTS)
    if mass.shape != (n_bset + n_qset, n_bset + n_qset):
        raise ValueError(f"unexpected A-set size {mass.shape}")
    q_mass = np.diag(mass[n_bset:, n_bset:])
    q_stiffness = stiffness[n_bset:, n_bset:]
    if not np.allclose(q_mass, 1.0):
        raise ValueError("Q-set mass is not mass-normalized; A-set order is not B-set then Q-set")
    if np.linalg.norm(q_stiffness - np.diag(np.diag(q_stiffness))) > 1.0e-6:
        raise ValueError("Q-set stiffness is not diagonal; A-set order is not B-set then Q-set")
    return {
        "mass": mass,
        "stiffness": stiffness,
        "displacement_otm": displacement_otm,
        "element_force_ltm": element_force_ltm,
        "n_bset": n_bset,
        "n_qset": n_qset,
    }


def identity() -> dict:
    bset = [
        {"grid": grid, "component": component}
        for grid in BSET_GRIDS
        for component in range(1, 7)
    ]
    qset = [{"spoint": spoint, "mode": index + 1} for index, spoint in enumerate(QSET_SPOINTS)]
    load_points = [
        {
            "name": "boundary",
            "grid": 3,
            "component": 1,
            "where": "B-set degree of freedom",
            "recovery_row": 12,
        },
        {
            "name": "interior",
            "grid": 1,
            "component": 3,
            "where": "omitted interior degree of freedom",
            "recovery_row": 2,
        },
    ]
    return {
        "bset": bset,
        "qset": qset,
        "recovery_grids": list(RECOVERY_GRIDS),
        "load_points": load_points,
    }


def characteristic_basis(model: dict, n_keep: int) -> np.ndarray:
    b = model["n_bset"]
    mass_bb = model["mass"][:b, :b]
    stiffness_bb = model["stiffness"][:b, :b]
    _, modes = eigh(stiffness_bb, mass_bb)
    return modes[:, :n_keep]


def reduce_delivery(model: dict, basis: np.ndarray) -> dict:
    n_bset = model["n_bset"]
    n_qset = model["n_qset"]
    n_keep = basis.shape[1]
    transform = np.zeros((n_bset + n_qset, n_qset + n_keep))
    transform[n_bset:, :n_qset] = np.eye(n_qset)
    transform[:n_bset, n_qset:] = basis
    return {
        "transform": transform,
        "mass": transform.T @ model["mass"] @ transform,
        "stiffness": transform.T @ model["stiffness"] @ transform,
        "basis": basis,
    }


def _solve(mass: np.ndarray, stiffness: np.ndarray, force: np.ndarray, omega: float, loss: float) -> np.ndarray:
    dynamic = (1.0 + 1j * loss) * stiffness - (omega**2) * mass
    return np.linalg.solve(dynamic, force)


def frequency_check(model: dict, reduced: dict, cutoff_hz: float = 50.0) -> dict:
    full_w, _ = eigh(model["stiffness"], model["mass"])
    red_w, _ = eigh(reduced["stiffness"], reduced["mass"])
    full_hz = np.sqrt(np.clip(full_w, 0.0, None)) / (2.0 * np.pi)
    red_hz = np.sqrt(np.clip(red_w, 0.0, None)) / (2.0 * np.pi)
    full_flex = full_hz[(full_hz > 0.1) & (full_hz < cutoff_hz)]
    red_flex = red_hz[(red_hz > 0.1) & (red_hz < cutoff_hz)]
    count = min(full_flex.size, red_flex.size)
    error = np.abs(red_flex[:count] - full_flex[:count]) / full_flex[:count]
    return {
        "cutoff_hz": cutoff_hz,
        "compared_modes": int(count),
        "max_frequency_error": float(np.max(error)),
        "full_frequencies_hz": full_flex[:count].tolist(),
        "reduced_frequencies_hz": red_flex[:count].tolist(),
    }


def load_point_check(model: dict, reduced: dict, load_point: dict, freq_hz: np.ndarray, loss: float) -> dict:
    physical = np.zeros(model["displacement_otm"].shape[0])
    physical[load_point["recovery_row"]] = 1.0
    force_cb = model["displacement_otm"].T @ physical
    force_red = reduced["transform"].T @ force_cb
    row = load_point["recovery_row"]
    u_cb = []
    u_red = []
    b_cb = []
    b_red = []
    f_cb = []
    f_red = []
    for freq in freq_hz:
        omega = 2.0 * np.pi * float(freq)
        q_cb = _solve(model["mass"], model["stiffness"], force_cb, omega, loss)
        q_red = _solve(reduced["mass"], reduced["stiffness"], force_red, omega, loss)
        q_expanded = reduced["transform"] @ q_red
        u_cb.append(model["displacement_otm"][row] @ q_cb)
        u_red.append(model["displacement_otm"][row] @ q_expanded)
        b_cb.append(q_cb[: model["n_bset"]])
        b_red.append(q_expanded[: model["n_bset"]])
        f_cb.append(model["element_force_ltm"] @ q_cb)
        f_red.append(model["element_force_ltm"] @ q_expanded)
    u_cb = np.asarray(u_cb)
    u_red = np.asarray(u_red)
    b_cb = np.asarray(b_cb)
    b_red = np.asarray(b_red)
    f_cb = np.asarray(f_cb)
    f_red = np.asarray(f_red)
    df = float(freq_hz[1] - freq_hz[0])

    def rms(values: np.ndarray) -> float:
        return float(np.sqrt(np.sum(np.abs(values) ** 2) * df))

    return {
        "load_point": {k: load_point[k] for k in ("name", "grid", "component", "where")},
        "displacement_frf_rms_error": float(np.linalg.norm(u_red - u_cb) / np.linalg.norm(u_cb)),
        "bset_displacement_frf_rms_error": float(np.linalg.norm(b_red - b_cb) / np.linalg.norm(b_cb)),
        "element_force_frf_rms_error": float(np.linalg.norm(f_red - f_cb) / np.linalg.norm(f_cb)),
        "broadband": {
            "input": "flat force power spectral density of 1 over the sweep band, structural damping 0.02",
            "displacement_rms_error": abs(rms(u_red) - rms(u_cb)) / rms(u_cb),
            "element_force_rms_error": abs(rms(f_red) - rms(f_cb)) / rms(f_cb),
        },
        "frequency_hz": freq_hz.tolist(),
        "displacement_magnitude_cb": np.abs(u_cb).tolist(),
        "displacement_magnitude_reduced": np.abs(u_red).tolist(),
    }


def main() -> None:
    model = load_delivery()
    ids = identity()
    n_keep = 6
    reduced = reduce_delivery(model, characteristic_basis(model, n_keep))
    full_w, _ = eigh(model["stiffness"], model["mass"])
    full_hz = np.sqrt(np.clip(full_w, 0.0, None)) / (2.0 * np.pi)
    flexible = full_hz[full_hz > 0.1]
    freq_hz = np.linspace(1.2 * float(flexible[0]), 50.0, 120)
    cases = [load_point_check(model, reduced, point, freq_hz, 0.02) for point in ids["load_points"]]
    result = {
        "delivery": "pyYeti outboard external superelement, Siemens Nastran 2020",
        "a_set_order": "B-set, then Q-set",
        "bset_count": len(ids["bset"]),
        "qset_count": len(ids["qset"]),
        "bset_grids": list(BSET_GRIDS),
        "qset_first": ids["qset"][0],
        "qset_last": ids["qset"][-1],
        "recovery_grid_count": len(ids["recovery_grids"]),
        "reduced_interface_modes": n_keep,
        "reduced_dof": model["n_qset"] + n_keep,
        "craig_bampton_dof": model["n_bset"] + model["n_qset"],
        "frequency": frequency_check(model, reduced),
        "band_hz": [float(freq_hz[0]), float(freq_hz[-1])],
        "cases": [
            {k: v for k, v in case.items() if k not in {"frequency_hz", "displacement_magnitude_cb", "displacement_magnitude_reduced"}}
            for case in cases
        ],
        "curves": {
            case["load_point"]["name"]: {
                "frequency_hz": case["frequency_hz"],
                "displacement_magnitude_cb": case["displacement_magnitude_cb"],
                "displacement_magnitude_reduced": case["displacement_magnitude_reduced"],
            }
            for case in cases
        },
        "limit": "The delivered B-set has 24 degrees of freedom. This checks a real OP4 and the grid, B-set, Q-set, and load-point identities. It is not a high B-set scaling case.",
    }
    OUT.write_text(json.dumps(result, indent=2))
    summary = {k: result[k] for k in result if k != "curves"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
