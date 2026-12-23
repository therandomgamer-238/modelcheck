"""Keep ShockSat boundary load grids physical while the rest of the B-set is reduced."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr

from proofs.shocksat_delivery.run_delivery import (
    characteristic_basis,
    frequency_check,
    load_delivery,
    load_point_check,
    reduce_delivery,
)

OUT = Path(__file__).resolve().parent / "force_local_results.json"
CUTOFF_HZ = 150.0
PATCHES = (1, 49, 81)
INTERFACE_MODES = 24


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    q, r, _ = qr(columns, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(r)) > 1.0e-8))
    return q[:, :rank]


def nearest_bset_grids(identity: dict, count: int) -> list[int]:
    origin = np.asarray(identity["bset_grid_xyz"][str(identity["load_points"][0]["grid"])], dtype=float)
    ranked = sorted(
        identity["bset_grids"],
        key=lambda grid: float(np.linalg.norm(np.asarray(identity["bset_grid_xyz"][str(grid)], dtype=float) - origin)),
    )
    return ranked[:count]


def keep_indices(identity: dict, grids: list[int]) -> np.ndarray:
    wanted = set(grids)
    return np.array(
        [index for index, item in enumerate(identity["bset"]) if item["grid"] in wanted],
        dtype=int,
    )


def keep_physical_transform(model: dict, keep: np.ndarray, n_modes: int) -> np.ndarray:
    n_bset = model["n_bset"]
    n_qset = model["n_qset"]
    rest = np.setdiff1d(np.arange(n_bset), keep)
    basis = characteristic_basis(model, n_modes)
    complement = _orthonormal(basis[rest, :])
    transform = np.zeros((n_bset + n_qset, n_qset + keep.size + complement.shape[1]))
    transform[n_bset:, :n_qset] = np.eye(n_qset)
    transform[keep, n_qset : n_qset + keep.size] = np.eye(keep.size)
    transform[rest, n_qset + keep.size :] = complement
    return transform


def force_errors(model: dict, transform: np.ndarray, freq_hz: np.ndarray) -> dict:
    from proofs.shocksat_delivery.run_delivery import _solve

    point = model["identity"]["load_points"][0]
    row = point["recovery_row"]
    physical = np.zeros(model["displacement_otm"].shape[0])
    physical[row] = 1.0
    force = model["displacement_otm"].T @ physical
    reduced_mass = transform.T @ model["mass"] @ transform
    reduced_stiffness = transform.T @ model["stiffness"] @ transform
    mask = np.ones(model["n_bset"], dtype=bool)
    mask[row] = False
    driven_err = 0.0
    driven = 0.0
    reaction_err = 0.0
    total = 0.0
    for freq in freq_hz:
        omega = 2.0 * np.pi * float(freq)
        q_cb = _solve(model["mass"], model["stiffness"], force, omega)
        q_red = _solve(reduced_mass, reduced_stiffness, transform.T @ force, omega)
        q_exp = transform @ q_red
        f_cb = model["force_ltm_a"] @ (-(omega**2) * q_cb) + model["force_ltm_d"] @ q_cb
        f_red = model["force_ltm_a"] @ (-(omega**2) * q_exp) + model["force_ltm_d"] @ q_exp
        driven_err += abs(f_red[row] - f_cb[row]) ** 2
        driven += abs(f_cb[row]) ** 2
        reaction_err += np.linalg.norm(f_red[mask] - f_cb[mask]) ** 2
        total += np.linalg.norm(f_cb) ** 2
    return {
        "driven_force_frf_rms_error": float(np.sqrt(driven_err / driven)),
        "reaction_force_error_over_total_force": float(np.sqrt(reaction_err / total)),
    }


def evaluate_patch(model: dict, grid_count: int, freq_hz: np.ndarray) -> dict:
    grids = nearest_bset_grids(model["identity"], grid_count)
    keep = keep_indices(model["identity"], grids)
    transform = keep_physical_transform(model, keep, INTERFACE_MODES)
    reduced = {
        "transform": transform,
        "mass": transform.T @ model["mass"] @ transform,
        "stiffness": transform.T @ model["stiffness"] @ transform,
    }
    cases = [load_point_check(model, reduced, point, freq_hz) for point in model["identity"]["load_points"]]
    return {
        "physical_grids": grid_count,
        "physical_bset_dofs": int(keep.size),
        "interface_modes": INTERFACE_MODES,
        "reduced_dof": int(transform.shape[1]),
        "frequency": frequency_check(model, reduced, CUTOFF_HZ),
        "boundary_force": force_errors(model, transform, freq_hz),
        "cases": [
            {
                "load": case["load_point"]["name"],
                "displacement_frf_rms_error": case["displacement_frf_rms_error"],
                "interface_force_frf_rms_error": case["interface_force_frf_rms_error"],
                "net_vertical_force_rms_error": case["broadband"]["net_vertical_force_rms_error"],
            }
            for case in cases
        ],
        "physical_grid_ids": grids,
    }


def main() -> None:
    model = load_delivery()
    full_hz = np.sqrt(np.clip(eigh(model["stiffness"], model["mass"], eigvals_only=True), 0.0, None)) / (2.0 * np.pi)
    flexible = full_hz[full_hz > 1.0]
    freq_hz = np.linspace(0.7 * float(flexible[0]), CUTOFF_HZ, 40)
    baseline = reduce_delivery(model, characteristic_basis(model, INTERFACE_MODES))
    result = {
        "band_hz": [float(freq_hz[0]), float(freq_hz[-1])],
        "baseline_24_modes": {
            "reduced_dof": model["n_qset"] + INTERFACE_MODES,
            "boundary_force": force_errors(model, baseline["transform"], freq_hz),
        },
        "patches": [evaluate_patch(model, count, freq_hz) for count in PATCHES],
    }
    OUT.write_text(json.dumps(result, indent=2))
    summary = {
        "baseline_driven_force_error": result["baseline_24_modes"]["boundary_force"]["driven_force_frf_rms_error"],
        "patches": [
            {
                "physical_grids": patch["physical_grids"],
                "reduced_dof": patch["reduced_dof"],
                "frequency_error": patch["frequency"]["max_frequency_error"],
                "driven_force_error": patch["boundary_force"]["driven_force_frf_rms_error"],
                "reaction_force_error_over_total_force": patch["boundary_force"]["reaction_force_error_over_total_force"],
            }
            for patch in result["patches"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
