"""Frequency-range and broadband checks for load-point recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proofs.bset_recovery.load_points import build_identity
from proofs.bset_recovery.model import build_two_plate_model
from proofs.bset_recovery.reduce import (
    build_craig_bampton,
    characteristic_constraint_basis,
    expand_reduced_state,
    harmonic_response,
    net_interface_force,
    recover_interface_force,
    reduce_with_basis,
    sparse_modal_solution,
)

OUT = Path(__file__).resolve().parent / "frequency_suite_results.json"


def _response(model, cb, reduced, load_point: dict, omega: float, alpha: float) -> dict:
    force = np.zeros(model.ndof_full)
    force[load_point["free_dof"]] = 1.0
    q_cb = harmonic_response(cb.mass, cb.stiffness, cb.transform.T @ force, omega, alpha)
    q_red = harmonic_response(reduced.mass, reduced.stiffness, reduced.transform.T @ force, omega, alpha)
    q_from_red = expand_reduced_state(reduced, cb, q_red)
    u_cb = cb.transform @ q_cb
    u_red = reduced.transform @ q_red
    f_cb = recover_interface_force(cb, q_cb, -(omega**2) * q_cb)
    f_red = recover_interface_force(cb, q_from_red, -(omega**2) * q_from_red)
    return {
        "u_cb": u_cb[load_point["free_dof"]],
        "u_red": u_red[load_point["free_dof"]],
        "f_cb": f_cb,
        "f_red": f_red,
        "net_cb": net_interface_force(model, f_cb),
        "net_red": net_interface_force(model, f_red),
    }


def _rel(reference: np.ndarray, value: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value - reference) / denom)


def sweep_load_point(model, cb, reduced, load_point: dict, freq_hz: np.ndarray, alpha: float) -> dict:
    rows = []
    for freq in freq_hz:
        omega = 2.0 * np.pi * float(freq)
        item = _response(model, cb, reduced, load_point, omega, alpha)
        rows.append(item)

    u_cb = np.array([row["u_cb"] for row in rows])
    u_red = np.array([row["u_red"] for row in rows])
    mag = np.abs(u_cb)
    floor = 0.01 * float(np.max(mag))
    disp_err = []
    force_err = []
    net_err = []
    for i, row in enumerate(rows):
        if mag[i] < floor:
            continue
        disp_err.append(abs(row["u_red"] - row["u_cb"]) / abs(row["u_cb"]))
        force_err.append(_rel(row["f_cb"], row["f_red"]))
        net_err.append(_rel(row["net_cb"], row["net_red"]))

    # Flat force power spectral density of 1 over the sweep band.
    df = float(freq_hz[1] - freq_hz[0])
    disp_rms_cb = float(np.sqrt(np.sum(np.abs(u_cb) ** 2) * df))
    disp_rms_red = float(np.sqrt(np.sum(np.abs(u_red) ** 2) * df))
    force_rms_cb = float(np.sqrt(np.sum([np.vdot(row["f_cb"], row["f_cb"]).real for row in rows]) * df))
    force_rms_red = float(np.sqrt(np.sum([np.vdot(row["f_red"], row["f_red"]).real for row in rows]) * df))
    net_rms_cb = float(np.sqrt(np.sum([np.vdot(row["net_cb"], row["net_cb"]).real for row in rows]) * df))
    net_rms_red = float(np.sqrt(np.sum([np.vdot(row["net_red"], row["net_red"]).real for row in rows]) * df))

    return {
        "load_point": {k: load_point[k] for k in ("name", "grid", "component", "where")},
        "frequency_hz": freq_hz.tolist(),
        "displacement_magnitude_cb": mag.tolist(),
        "displacement_magnitude_reduced": np.abs(u_red).tolist(),
        "displacement_frf_rms_error": float(np.linalg.norm(u_red - u_cb) / np.linalg.norm(u_cb)),
        "median_displacement_error": float(np.median(disp_err)),
        "max_displacement_error": float(np.max(disp_err)),
        "median_nodal_force_error": float(np.median(force_err)),
        "max_nodal_force_error": float(np.max(force_err)),
        "median_net_force_error": float(np.median(net_err)),
        "broadband": {
            "input": "flat force power spectral density of 1 over the sweep band",
            "displacement_rms_cb": disp_rms_cb,
            "displacement_rms_reduced": disp_rms_red,
            "displacement_rms_error": abs(disp_rms_red - disp_rms_cb) / disp_rms_cb,
            "nodal_force_rms_cb": force_rms_cb,
            "nodal_force_rms_reduced": force_rms_red,
            "nodal_force_rms_error": abs(force_rms_red - force_rms_cb) / force_rms_cb,
            "net_force_rms_cb": net_rms_cb,
            "net_force_rms_reduced": net_rms_red,
            "net_force_rms_error": abs(net_rms_red - net_rms_cb) / net_rms_cb,
        },
    }


def main() -> None:
    model = build_two_plate_model()
    cb = build_craig_bampton(model, 12)
    reduced = reduce_with_basis(cb, characteristic_constraint_basis(cb, 9), "characteristic constraint, 9 modes")
    identity = build_identity(model, cb)
    full_freq, _ = sparse_modal_solution(model.mass, model.stiffness, 8)
    alpha = 2.0 * 0.01 * (2.0 * np.pi * float(full_freq[0]))
    freq_hz = np.linspace(0.5 * float(full_freq[0]), 1.15 * float(full_freq[7]), 120)
    cases = [sweep_load_point(model, cb, reduced, point, freq_hz, alpha) for point in identity["load_points"]]
    result = {
        "band_hz": [float(freq_hz[0]), float(freq_hz[-1])],
        "reduced_interface_modes": 9,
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
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("band_hz", "reduced_interface_modes", "cases")}, indent=2))


if __name__ == "__main__":
    main()
